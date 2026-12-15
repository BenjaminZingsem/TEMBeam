#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <climits>

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr unsigned int THREADS_PER_BLOCK = 256;
// Bound individual launches for Windows watchdog safety while particle SoA
// state remains resident on the selected device.
constexpr unsigned int STEPS_PER_LAUNCH = 1024;
constexpr unsigned long long NO_INVALID_PARTICLE = ULLONG_MAX;

__device__ __forceinline__ double gamma_from_momentum(
    double px, double py, double pz, double mass_kg) {
    const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    const double scaled_norm = hypot(hypot(px / mass_times_c, py / mass_times_c),
                                     pz / mass_times_c);
    return hypot(1.0, scaled_norm);
}

__device__ __forceinline__ bool glaser_position_is_valid(
    double x,
    double y,
    double z,
    double center_x,
    double center_y,
    double validity_radius,
    double validity_z_min,
    double validity_z_max) {
    if (!(isfinite(x) && isfinite(y) && isfinite(z))) {
        return false;
    }
    const double radial = hypot(x - center_x, y - center_y);
    return radial <= validity_radius && z >= validity_z_min &&
           z <= validity_z_max;
}

__device__ __forceinline__ void glaser_magnetic_field(
    double x,
    double y,
    double z,
    double peak_magnetic,
    double center_x,
    double center_y,
    double center_z,
    double characteristic_length,
    double* magnetic_x,
    double* magnetic_y,
    double* magnetic_z) {
    const double local_x = x - center_x;
    const double local_y = y - center_y;
    const double scaled_z = (z - center_z) / characteristic_length;
    const double scaled_z_squared = scaled_z * scaled_z;
    const double denominator = 1.0 + scaled_z_squared;
    const double denominator_squared = denominator * denominator;
    const double denominator_cubed = denominator_squared * denominator;
    const double denominator_fourth = denominator_cubed * denominator;
    const double length_squared = characteristic_length * characteristic_length;
    const double length_cubed = length_squared * characteristic_length;
    const double axial = peak_magnetic / denominator;
    const double first = -2.0 * peak_magnetic * scaled_z /
                         (characteristic_length * denominator_squared);
    const double second = peak_magnetic * (-2.0 + 6.0 * scaled_z_squared) /
                          (length_squared * denominator_cubed);
    const double third = 24.0 * peak_magnetic * scaled_z *
                         (1.0 - scaled_z_squared) /
                         (length_cubed * denominator_fourth);
    const double radial_squared = local_x * local_x + local_y * local_y;
    const double radial_factor = -0.5 * first + 0.0625 * radial_squared * third;
    *magnetic_x = local_x * radial_factor;
    *magnetic_y = local_y * radial_factor;
    *magnetic_z = axial - 0.25 * radial_squared * second;
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELD_TO_F32>
__global__ void glaser_push_f64(
    double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ z,
    double* __restrict__ px,
    double* __restrict__ py,
    double* __restrict__ pz,
    std::size_t particle_count,
    double peak_magnetic,
    double center_x,
    double center_y,
    double center_z,
    double characteristic_length,
    double validity_radius,
    double validity_z_min,
    double validity_z_max,
    double charge_c,
    double mass_kg,
    double dt_s,
    unsigned int step_count,
    unsigned long long* invalid_particle) {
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
    const double magnetic_prefactor = charge_c * dt_s / (2.0 * mass_kg);

    for (unsigned int step = 0; step < step_count; ++step) {
        const double old_gamma =
            gamma_from_momentum(local_px, local_py, local_pz, mass_kg);
        const double old_inverse_relativistic_mass = 1.0 / (old_gamma * mass_kg);
        const double old_vx = local_px * old_inverse_relativistic_mass;
        const double old_vy = local_py * old_inverse_relativistic_mass;
        const double old_vz = local_pz * old_inverse_relativistic_mass;
        const double midpoint_x = local_x + 0.5 * dt_s * old_vx;
        const double midpoint_y = local_y + 0.5 * dt_s * old_vy;
        const double midpoint_z = local_z + 0.5 * dt_s * old_vz;
        if (!glaser_position_is_valid(
                midpoint_x, midpoint_y, midpoint_z, center_x, center_y,
                validity_radius, validity_z_min, validity_z_max)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        double magnetic_x;
        double magnetic_y;
        double magnetic_z;
        glaser_magnetic_field(
            midpoint_x, midpoint_y, midpoint_z, peak_magnetic, center_x,
            center_y, center_z, characteristic_length, &magnetic_x, &magnetic_y,
            &magnetic_z);
        if (QUANTIZE_FIELD_TO_F32) {
            magnetic_x = static_cast<double>(static_cast<float>(magnetic_x));
            magnetic_y = static_cast<double>(static_cast<float>(magnetic_y));
            magnetic_z = static_cast<double>(static_cast<float>(magnetic_z));
        }
        if (!(isfinite(magnetic_x) && isfinite(magnetic_y) &&
              isfinite(magnetic_z))) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        const double beta_x = magnetic_prefactor * magnetic_x;
        const double beta_y = magnetic_prefactor * magnetic_y;
        const double beta_z = magnetic_prefactor * magnetic_z;
        double rotation_gamma = old_gamma;
        if (HIGUERA_CARY) {
            // Higuera and Cary, Phys. Plasmas 24, 052104 (2017), Eq. (20),
            // rewritten for mechanical momentum p = m u.
            const double beta_squared =
                beta_x * beta_x + beta_y * beta_y + beta_z * beta_z;
            const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
            const double beta_dot_u_over_c =
                beta_x * (local_px / mass_times_c) +
                beta_y * (local_py / mass_times_c) +
                beta_z * (local_pz / mass_times_c);
            const double a = old_gamma * old_gamma - beta_squared;
            const double b = beta_squared +
                             beta_dot_u_over_c * beta_dot_u_over_c;
            const double discriminant_sqrt = hypot(a, 2.0 * sqrt(b));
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

        const double p_prime_x = local_px + local_py * tz - local_pz * ty;
        const double p_prime_y = local_py + local_pz * tx - local_px * tz;
        const double p_prime_z = local_pz + local_px * ty - local_py * tx;
        const double new_px = local_px + p_prime_y * sz - p_prime_z * sy;
        const double new_py = local_py + p_prime_z * sx - p_prime_x * sz;
        const double new_pz = local_pz + p_prime_x * sy - p_prime_y * sx;

        const double new_gamma =
            gamma_from_momentum(new_px, new_py, new_pz, mass_kg);
        const double new_inverse_relativistic_mass = 1.0 / (new_gamma * mass_kg);
        const double new_x = local_x + 0.5 * dt_s *
            (old_vx + new_px * new_inverse_relativistic_mass);
        const double new_y = local_y + 0.5 * dt_s *
            (old_vy + new_py * new_inverse_relativistic_mass);
        const double new_z = local_z + 0.5 * dt_s *
            (old_vz + new_pz * new_inverse_relativistic_mass);
        if (!glaser_position_is_valid(
                new_x, new_y, new_z, center_x, center_y, validity_radius,
                validity_z_min, validity_z_max)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }
        local_x = new_x;
        local_y = new_y;
        local_z = new_z;
        local_px = new_px;
        local_py = new_py;
        local_pz = new_pz;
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

__device__ __forceinline__ void glaser_magnetic_field_f32(
    float x,
    float y,
    float z,
    float peak_magnetic,
    float center_x,
    float center_y,
    float center_z,
    float characteristic_length,
    float* magnetic_x,
    float* magnetic_y,
    float* magnetic_z) {
    const float local_x = x - center_x;
    const float local_y = y - center_y;
    const float scaled_z = (z - center_z) / characteristic_length;
    const float scaled_z_squared = scaled_z * scaled_z;
    const float denominator = 1.0f + scaled_z_squared;
    const float denominator_squared = denominator * denominator;
    const float denominator_cubed = denominator_squared * denominator;
    const float denominator_fourth = denominator_cubed * denominator;
    const float length_squared = characteristic_length * characteristic_length;
    const float length_cubed = length_squared * characteristic_length;
    const float axial = peak_magnetic / denominator;
    const float first = -2.0f * peak_magnetic * scaled_z /
                        (characteristic_length * denominator_squared);
    const float second = peak_magnetic * (-2.0f + 6.0f * scaled_z_squared) /
                         (length_squared * denominator_cubed);
    const float third = 24.0f * peak_magnetic * scaled_z *
                        (1.0f - scaled_z_squared) /
                        (length_cubed * denominator_fourth);
    const float radial_squared = local_x * local_x + local_y * local_y;
    const float radial_factor = -0.5f * first + 0.0625f * radial_squared * third;
    *magnetic_x = local_x * radial_factor;
    *magnetic_y = local_y * radial_factor;
    *magnetic_z = axial - 0.25f * radial_squared * second;
}

template <bool HIGUERA_CARY>
__global__ void glaser_push_f32(
    float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ z,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    std::size_t particle_count,
    float peak_magnetic,
    float center_x,
    float center_y,
    float center_z,
    float characteristic_length,
    double validity_center_x,
    double validity_center_y,
    double validity_radius,
    double validity_z_min,
    double validity_z_max,
    float charge_c,
    float mass_kg,
    float dt_s,
    unsigned int step_count,
    unsigned long long* invalid_particle) {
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
    const float magnetic_prefactor = charge_c * dt_s / (2.0f * mass_kg);

    for (unsigned int step = 0; step < step_count; ++step) {
        const float old_gamma =
            gamma_from_momentum_f32(local_px, local_py, local_pz, mass_kg);
        const float old_inverse_relativistic_mass = 1.0f / (old_gamma * mass_kg);
        const float old_vx = local_px * old_inverse_relativistic_mass;
        const float old_vy = local_py * old_inverse_relativistic_mass;
        const float old_vz = local_pz * old_inverse_relativistic_mass;
        const float midpoint_x = local_x + 0.5f * dt_s * old_vx;
        const float midpoint_y = local_y + 0.5f * dt_s * old_vy;
        const float midpoint_z = local_z + 0.5f * dt_s * old_vz;
        if (!glaser_position_is_valid(
                static_cast<double>(midpoint_x),
                static_cast<double>(midpoint_y),
                static_cast<double>(midpoint_z), validity_center_x,
                validity_center_y, validity_radius, validity_z_min,
                validity_z_max)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        float magnetic_x;
        float magnetic_y;
        float magnetic_z;
        glaser_magnetic_field_f32(
            midpoint_x, midpoint_y, midpoint_z, peak_magnetic, center_x,
            center_y, center_z, characteristic_length, &magnetic_x, &magnetic_y,
            &magnetic_z);
        if (!(isfinite(magnetic_x) && isfinite(magnetic_y) &&
              isfinite(magnetic_z))) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        const float beta_x = magnetic_prefactor * magnetic_x;
        const float beta_y = magnetic_prefactor * magnetic_y;
        const float beta_z = magnetic_prefactor * magnetic_z;
        float rotation_gamma = old_gamma;
        if (HIGUERA_CARY) {
            const float beta_squared =
                beta_x * beta_x + beta_y * beta_y + beta_z * beta_z;
            const float mass_times_c = mass_kg * 299792458.0f;
            const float beta_dot_u_over_c =
                beta_x * (local_px / mass_times_c) +
                beta_y * (local_py / mass_times_c) +
                beta_z * (local_pz / mass_times_c);
            const float a = old_gamma * old_gamma - beta_squared;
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

        const float p_prime_x = local_px + local_py * tz - local_pz * ty;
        const float p_prime_y = local_py + local_pz * tx - local_px * tz;
        const float p_prime_z = local_pz + local_px * ty - local_py * tx;
        const float new_px = local_px + p_prime_y * sz - p_prime_z * sy;
        const float new_py = local_py + p_prime_z * sx - p_prime_x * sz;
        const float new_pz = local_pz + p_prime_x * sy - p_prime_y * sx;

        const float new_gamma =
            gamma_from_momentum_f32(new_px, new_py, new_pz, mass_kg);
        const float new_inverse_relativistic_mass = 1.0f / (new_gamma * mass_kg);
        const float new_x = local_x + 0.5f * dt_s *
            (old_vx + new_px * new_inverse_relativistic_mass);
        const float new_y = local_y + 0.5f * dt_s *
            (old_vy + new_py * new_inverse_relativistic_mass);
        const float new_z = local_z + 0.5f * dt_s *
            (old_vz + new_pz * new_inverse_relativistic_mass);
        if (!glaser_position_is_valid(
                static_cast<double>(new_x), static_cast<double>(new_y),
                static_cast<double>(new_z), validity_center_x,
                validity_center_y, validity_radius, validity_z_min,
                validity_z_max)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }
        local_x = new_x;
        local_y = new_y;
        local_z = new_z;
        local_px = new_px;
        local_py = new_py;
        local_pz = new_pz;
    }

    x[index] = local_x;
    y[index] = local_y;
    z[index] = local_z;
    px[index] = local_px;
    py[index] = local_py;
    pz[index] = local_pz;
}

}  // namespace

extern "C" int tembeam_cuda_run_glaser_f64(
    int device_index,
    std::size_t particle_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    double peak_magnetic,
    double center_x,
    double center_y,
    double center_z,
    double characteristic_length,
    double validity_radius,
    double validity_z_min,
    double validity_z_max,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    int integrator,
    int quantize_field_to_f32,
    std::uint64_t* invalid_particle_index) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || invalid_particle_index == nullptr ||
        step_count == 0 || (integrator != 0 && integrator != 1) ||
        (quantize_field_to_f32 != 0 && quantize_field_to_f32 != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    *invalid_particle_index = NO_INVALID_PARTICLE;

    double* device_x = nullptr;
    double* device_y = nullptr;
    double* device_z = nullptr;
    double* device_px = nullptr;
    double* device_py = nullptr;
    double* device_pz = nullptr;
    unsigned long long* device_invalid_particle = nullptr;
    const std::size_t bytes = particle_count * sizeof(double);

#define TEMBEAM_CUDA_CHECK(operation)        \
    do {                                     \
        status = (operation);                \
        if (status != cudaSuccess) goto end; \
    } while (false)

    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_x, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_y, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_z, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_px, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_py, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_pz, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_invalid_particle,
                                  sizeof(unsigned long long)));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_x, host_x, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_y, host_y, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_z, host_z, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_px, host_px, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_py, host_py, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_pz, host_pz, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_invalid_particle, invalid_particle_index,
                                  sizeof(unsigned long long), cudaMemcpyHostToDevice));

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
            if (integrator == 0 && quantize_field_to_f32 == 0) {
                glaser_push_f64<false, false><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_radius, validity_z_min,
                    validity_z_max, charge_c, mass_kg, dt_s, launch_steps,
                    device_invalid_particle);
            } else if (integrator == 1 && quantize_field_to_f32 == 0) {
                glaser_push_f64<true, false><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_radius, validity_z_min,
                    validity_z_max, charge_c, mass_kg, dt_s, launch_steps,
                    device_invalid_particle);
            } else if (integrator == 0) {
                glaser_push_f64<false, true><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_radius, validity_z_min,
                    validity_z_max, charge_c, mass_kg, dt_s, launch_steps,
                    device_invalid_particle);
            } else {
                glaser_push_f64<true, true><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_radius, validity_z_min,
                    validity_z_max, charge_c, mass_kg, dt_s, launch_steps,
                    device_invalid_particle);
            }
            status = cudaGetLastError();
            if (status != cudaSuccess) {
                goto end;
            }
            TEMBEAM_CUDA_CHECK(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) {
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
    if (device_x != nullptr) cudaFree(device_x);
    if (device_y != nullptr) cudaFree(device_y);
    if (device_z != nullptr) cudaFree(device_z);
    if (device_px != nullptr) cudaFree(device_px);
    if (device_py != nullptr) cudaFree(device_py);
    if (device_pz != nullptr) cudaFree(device_pz);
    if (device_invalid_particle != nullptr) cudaFree(device_invalid_particle);
#undef TEMBEAM_CUDA_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_glaser_f32(
    int device_index,
    std::size_t particle_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    float peak_magnetic,
    float center_x,
    float center_y,
    float center_z,
    float characteristic_length,
    double validity_center_x,
    double validity_center_y,
    double validity_radius,
    double validity_z_min,
    double validity_z_max,
    float charge_c,
    float mass_kg,
    float dt_s,
    std::uint64_t step_count,
    int integrator,
    std::uint64_t* invalid_particle_index) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || invalid_particle_index == nullptr ||
        step_count == 0 || (integrator != 0 && integrator != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    *invalid_particle_index = NO_INVALID_PARTICLE;

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_z = nullptr;
    float* device_px = nullptr;
    float* device_py = nullptr;
    float* device_pz = nullptr;
    unsigned long long* device_invalid_particle = nullptr;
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
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_invalid_particle,
                                      sizeof(unsigned long long)));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_x, host_x, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_y, host_y, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_z, host_z, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_px, host_px, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_py, host_py, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_pz, host_pz, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_invalid_particle, invalid_particle_index,
                                      sizeof(unsigned long long), cudaMemcpyHostToDevice));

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
                glaser_push_f32<false><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_center_x, validity_center_y,
                    validity_radius, validity_z_min, validity_z_max, charge_c,
                    mass_kg, dt_s, launch_steps, device_invalid_particle);
            } else {
                glaser_push_f32<true><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, peak_magnetic, center_x, center_y, center_z,
                    characteristic_length, validity_center_x, validity_center_y,
                    validity_radius, validity_z_min, validity_z_max, charge_c,
                    mass_kg, dt_s, launch_steps, device_invalid_particle);
            }
            status = cudaGetLastError();
            if (status != cudaSuccess) {
                goto end_f32;
            }
            TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) {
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
    if (device_invalid_particle != nullptr) cudaFree(device_invalid_particle);
#undef TEMBEAM_CUDA_CHECK_F32
    return static_cast<int>(status);
}
