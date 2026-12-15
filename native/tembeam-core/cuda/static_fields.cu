#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr unsigned int THREADS_PER_BLOCK = 256;
constexpr unsigned int STEPS_PER_LAUNCH = 1024;
constexpr unsigned long long NO_INVALID_PARTICLE = ULLONG_MAX;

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

static_assert(sizeof(StaticGlaserF64) == 64 && alignof(StaticGlaserF64) == 8,
              "StaticGlaserF64 ABI layout changed");
static_assert(sizeof(StaticGlaserF32) == 64 && alignof(StaticGlaserF32) == 8,
              "StaticGlaserF32 ABI layout changed");

__device__ __forceinline__ double gamma_from_momentum(
    double px, double py, double pz, double mass_kg) {
    const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    const double scaled_norm = hypot(hypot(px / mass_times_c, py / mass_times_c),
                                     pz / mass_times_c);
    return hypot(1.0, scaled_norm);
}

__device__ __forceinline__ float gamma_from_momentum_f32(
    float px, float py, float pz, float mass_kg) {
    const float mass_times_c = mass_kg * 299792458.0f;
    const float scaled_norm = hypotf(hypotf(px / mass_times_c, py / mass_times_c),
                                     pz / mass_times_c);
    return hypotf(1.0f, scaled_norm);
}

__device__ __forceinline__ bool position_is_valid(
    double x, double y, double z, const StaticGlaserF64& field) {
    const double radial = hypot(x - field.center_x, y - field.center_y);
    return radial <= field.validity_radius && z >= field.validity_z_min &&
        z <= field.validity_z_max;
}

__device__ __forceinline__ bool position_is_valid_f32(
    double x, double y, double z, const StaticGlaserF32& field) {
    const double radial =
        hypot(x - field.validity_center_x, y - field.validity_center_y);
    return radial <= field.validity_radius && z >= field.validity_z_min &&
        z <= field.validity_z_max;
}

__device__ __forceinline__ void sample_glaser(
    double x, double y, double z, const StaticGlaserF64& field,
    double* magnetic_x, double* magnetic_y, double* magnetic_z) {
    const double local_x = x - field.center_x;
    const double local_y = y - field.center_y;
    const double normalized_axial =
        (z - field.center_z) / field.characteristic_length;
    const double denominator = 1.0 + normalized_axial * normalized_axial;
    const double axial = field.peak_magnetic / denominator;
    const double first = -2.0 * field.peak_magnetic * normalized_axial /
        (field.characteristic_length * denominator * denominator);
    const double length_squared =
        field.characteristic_length * field.characteristic_length;
    const double denominator_cubed =
        denominator * denominator * denominator;
    const double second = field.peak_magnetic *
        (-2.0 + 6.0 * normalized_axial * normalized_axial) /
        (length_squared * denominator_cubed);
    const double third = 24.0 * field.peak_magnetic * normalized_axial *
        (1.0 - normalized_axial * normalized_axial) /
        (length_squared * field.characteristic_length * denominator_cubed *
         denominator);
    const double radial_squared = local_x * local_x + local_y * local_y;
    const double radial_factor = -0.5 * first + 0.0625 * radial_squared * third;
    *magnetic_x = local_x * radial_factor;
    *magnetic_y = local_y * radial_factor;
    *magnetic_z = axial - 0.25 * radial_squared * second;
}

__device__ __forceinline__ void sample_glaser_f32(
    float x, float y, float z, const StaticGlaserF32& field,
    float* magnetic_x, float* magnetic_y, float* magnetic_z) {
    const float local_x = x - field.center_x;
    const float local_y = y - field.center_y;
    const float normalized_axial =
        (z - field.center_z) / field.characteristic_length;
    const float denominator = 1.0f + normalized_axial * normalized_axial;
    const float axial = field.peak_magnetic / denominator;
    const float first = -2.0f * field.peak_magnetic * normalized_axial /
        (field.characteristic_length * denominator * denominator);
    const float length_squared =
        field.characteristic_length * field.characteristic_length;
    const float denominator_cubed = denominator * denominator * denominator;
    const float second = field.peak_magnetic *
        (-2.0f + 6.0f * normalized_axial * normalized_axial) /
        (length_squared * denominator_cubed);
    const float third = 24.0f * field.peak_magnetic * normalized_axial *
        (1.0f - normalized_axial * normalized_axial) /
        (length_squared * field.characteristic_length * denominator_cubed *
         denominator);
    const float radial_squared = local_x * local_x + local_y * local_y;
    const float radial_factor =
        -0.5f * first + 0.0625f * radial_squared * third;
    *magnetic_x = local_x * radial_factor;
    *magnetic_y = local_y * radial_factor;
    *magnetic_z = axial - 0.25f * radial_squared * second;
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS>
__global__ void static_program_push_f64(
    double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ z,
    double* __restrict__ px,
    double* __restrict__ py,
    double* __restrict__ pz,
    std::size_t particle_count,
    const StaticGlaserF64* __restrict__ glaser_fields,
    std::size_t glaser_count,
    double electric_x,
    double electric_y,
    double electric_z,
    double uniform_magnetic_x,
    double uniform_magnetic_y,
    double uniform_magnetic_z,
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
    if (QUANTIZE_FIELDS) {
        electric_x = static_cast<double>(static_cast<float>(electric_x));
        electric_y = static_cast<double>(static_cast<float>(electric_y));
        electric_z = static_cast<double>(static_cast<float>(electric_z));
        uniform_magnetic_x =
            static_cast<double>(static_cast<float>(uniform_magnetic_x));
        uniform_magnetic_y =
            static_cast<double>(static_cast<float>(uniform_magnetic_y));
        uniform_magnetic_z =
            static_cast<double>(static_cast<float>(uniform_magnetic_z));
    }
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
        const double midpoint_x = local_x + 0.5 * dt_s * old_vx;
        const double midpoint_y = local_y + 0.5 * dt_s * old_vy;
        const double midpoint_z = local_z + 0.5 * dt_s * old_vz;

        double magnetic_x = uniform_magnetic_x;
        double magnetic_y = uniform_magnetic_y;
        double magnetic_z = uniform_magnetic_z;
        for (std::size_t field_index = 0; field_index < glaser_count;
             ++field_index) {
            const StaticGlaserF64 field = glaser_fields[field_index];
            if (!position_is_valid(midpoint_x, midpoint_y, midpoint_z, field)) {
                atomicMin(invalid_particle,
                          static_cast<unsigned long long>(index));
                return;
            }
            double sample_x;
            double sample_y;
            double sample_z;
            sample_glaser(midpoint_x, midpoint_y, midpoint_z, field,
                          &sample_x, &sample_y, &sample_z);
            if (QUANTIZE_FIELDS) {
                sample_x = static_cast<double>(static_cast<float>(sample_x));
                sample_y = static_cast<double>(static_cast<float>(sample_y));
                sample_z = static_cast<double>(static_cast<float>(sample_z));
            }
            magnetic_x += sample_x;
            magnetic_y += sample_y;
            magnetic_z += sample_z;
        }
        if (!(isfinite(magnetic_x) && isfinite(magnetic_y) &&
              isfinite(magnetic_z))) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        const double p_minus_x = local_px + electric_half_x;
        const double p_minus_y = local_py + electric_half_y;
        const double p_minus_z = local_pz + electric_half_z;
        const double beta_x = magnetic_prefactor * magnetic_x;
        const double beta_y = magnetic_prefactor * magnetic_y;
        const double beta_z = magnetic_prefactor * magnetic_z;
        double rotation_gamma =
            gamma_from_momentum(p_minus_x, p_minus_y, p_minus_z, mass_kg);
        if (HIGUERA_CARY) {
            const double beta_squared =
                beta_x * beta_x + beta_y * beta_y + beta_z * beta_z;
            const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
            const double beta_dot_u_over_c =
                beta_x * (p_minus_x / mass_times_c) +
                beta_y * (p_minus_y / mass_times_c) +
                beta_z * (p_minus_z / mass_times_c);
            const double a = rotation_gamma * rotation_gamma - beta_squared;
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
        const double p_prime_x = p_minus_x + p_minus_y * tz - p_minus_z * ty;
        const double p_prime_y = p_minus_y + p_minus_z * tx - p_minus_x * tz;
        const double p_prime_z = p_minus_z + p_minus_x * ty - p_minus_y * tx;
        const double new_px =
            p_minus_x + p_prime_y * sz - p_prime_z * sy + electric_half_x;
        const double new_py =
            p_minus_y + p_prime_z * sx - p_prime_x * sz + electric_half_y;
        const double new_pz =
            p_minus_z + p_prime_x * sy - p_prime_y * sx + electric_half_z;

        const double new_gamma =
            gamma_from_momentum(new_px, new_py, new_pz, mass_kg);
        const double new_inverse_relativistic_mass = 1.0 / (new_gamma * mass_kg);
        const double new_x = local_x + 0.5 * dt_s *
            (old_vx + new_px * new_inverse_relativistic_mass);
        const double new_y = local_y + 0.5 * dt_s *
            (old_vy + new_py * new_inverse_relativistic_mass);
        const double new_z = local_z + 0.5 * dt_s *
            (old_vz + new_pz * new_inverse_relativistic_mass);
        for (std::size_t field_index = 0; field_index < glaser_count;
             ++field_index) {
            if (!position_is_valid(new_x, new_y, new_z,
                                   glaser_fields[field_index])) {
                atomicMin(invalid_particle,
                          static_cast<unsigned long long>(index));
                return;
            }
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

template <bool HIGUERA_CARY>
__global__ void static_program_push_f32(
    float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ z,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    std::size_t particle_count,
    const StaticGlaserF32* __restrict__ glaser_fields,
    std::size_t glaser_count,
    float electric_x,
    float electric_y,
    float electric_z,
    float uniform_magnetic_x,
    float uniform_magnetic_y,
    float uniform_magnetic_z,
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
    const float electric_half_x = charge_c * electric_x * dt_s * 0.5f;
    const float electric_half_y = charge_c * electric_y * dt_s * 0.5f;
    const float electric_half_z = charge_c * electric_z * dt_s * 0.5f;
    const float magnetic_prefactor = charge_c * dt_s / (2.0f * mass_kg);

    for (unsigned int step = 0; step < step_count; ++step) {
        const float old_gamma =
            gamma_from_momentum_f32(local_px, local_py, local_pz, mass_kg);
        const float old_inverse_relativistic_mass =
            1.0f / (old_gamma * mass_kg);
        const float old_vx = local_px * old_inverse_relativistic_mass;
        const float old_vy = local_py * old_inverse_relativistic_mass;
        const float old_vz = local_pz * old_inverse_relativistic_mass;
        const float midpoint_x = local_x + 0.5f * dt_s * old_vx;
        const float midpoint_y = local_y + 0.5f * dt_s * old_vy;
        const float midpoint_z = local_z + 0.5f * dt_s * old_vz;

        float magnetic_x = uniform_magnetic_x;
        float magnetic_y = uniform_magnetic_y;
        float magnetic_z = uniform_magnetic_z;
        for (std::size_t field_index = 0; field_index < glaser_count;
             ++field_index) {
            const StaticGlaserF32 field = glaser_fields[field_index];
            if (!position_is_valid_f32(
                    static_cast<double>(midpoint_x),
                    static_cast<double>(midpoint_y),
                    static_cast<double>(midpoint_z), field)) {
                atomicMin(invalid_particle,
                          static_cast<unsigned long long>(index));
                return;
            }
            float sample_x;
            float sample_y;
            float sample_z;
            sample_glaser_f32(midpoint_x, midpoint_y, midpoint_z, field,
                              &sample_x, &sample_y, &sample_z);
            magnetic_x += sample_x;
            magnetic_y += sample_y;
            magnetic_z += sample_z;
        }
        if (!(isfinite(magnetic_x) && isfinite(magnetic_y) &&
              isfinite(magnetic_z))) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index));
            return;
        }

        const float p_minus_x = local_px + electric_half_x;
        const float p_minus_y = local_py + electric_half_y;
        const float p_minus_z = local_pz + electric_half_z;
        const float beta_x = magnetic_prefactor * magnetic_x;
        const float beta_y = magnetic_prefactor * magnetic_y;
        const float beta_z = magnetic_prefactor * magnetic_z;
        float rotation_gamma = gamma_from_momentum_f32(
            p_minus_x, p_minus_y, p_minus_z, mass_kg);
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
        const float new_px =
            p_minus_x + p_prime_y * sz - p_prime_z * sy + electric_half_x;
        const float new_py =
            p_minus_y + p_prime_z * sx - p_prime_x * sz + electric_half_y;
        const float new_pz =
            p_minus_z + p_prime_x * sy - p_prime_y * sx + electric_half_z;
        const float new_gamma =
            gamma_from_momentum_f32(new_px, new_py, new_pz, mass_kg);
        const float new_inverse_relativistic_mass =
            1.0f / (new_gamma * mass_kg);
        const float new_x = local_x + 0.5f * dt_s *
            (old_vx + new_px * new_inverse_relativistic_mass);
        const float new_y = local_y + 0.5f * dt_s *
            (old_vy + new_py * new_inverse_relativistic_mass);
        const float new_z = local_z + 0.5f * dt_s *
            (old_vz + new_pz * new_inverse_relativistic_mass);
        for (std::size_t field_index = 0; field_index < glaser_count;
             ++field_index) {
            if (!position_is_valid_f32(
                    static_cast<double>(new_x), static_cast<double>(new_y),
                    static_cast<double>(new_z), glaser_fields[field_index])) {
                atomicMin(invalid_particle,
                          static_cast<unsigned long long>(index));
                return;
            }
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

cudaError_t launch_f64(
    int integrator, int mixed_fields, dim3 blocks,
    double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticGlaserF64* glaser_fields,
    std::size_t glaser_count, const double* uniform_electric,
    const double* uniform_magnetic, double charge_c, double mass_kg,
    double dt_s, unsigned int steps, unsigned long long* invalid_particle) {
    if (integrator == 0 && mixed_fields == 0) {
        static_program_push_f64<false, false><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    } else if (integrator == 1 && mixed_fields == 0) {
        static_program_push_f64<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    } else if (integrator == 0) {
        static_program_push_f64<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    } else {
        static_program_push_f64<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    }
    return cudaGetLastError();
}

cudaError_t launch_f32(
    int integrator, dim3 blocks,
    float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticGlaserF32* glaser_fields,
    std::size_t glaser_count, const float* uniform_electric,
    const float* uniform_magnetic, float charge_c, float mass_kg,
    float dt_s, unsigned int steps, unsigned long long* invalid_particle) {
    if (integrator == 0) {
        static_program_push_f32<false><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    } else {
        static_program_push_f32<true><<<blocks, THREADS_PER_BLOCK>>>(
            x, y, z, px, py, pz, particle_count, glaser_fields, glaser_count,
            uniform_electric[0], uniform_electric[1], uniform_electric[2],
            uniform_magnetic[0], uniform_magnetic[1], uniform_magnetic[2],
            charge_c, mass_kg, dt_s, steps, invalid_particle);
    }
    return cudaGetLastError();
}

}  // namespace

extern "C" int tembeam_cuda_run_static_program_f64(
    int device_index,
    std::size_t particle_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    const StaticGlaserF64* host_glaser_fields,
    std::size_t glaser_count,
    const double* uniform_electric,
    const double* uniform_magnetic,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double remainder_dt_s,
    int integrator,
    int mixed_fields,
    std::uint64_t* invalid_particle_index) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || host_glaser_fields == nullptr ||
        glaser_count == 0 || uniform_electric == nullptr ||
        uniform_magnetic == nullptr || invalid_particle_index == nullptr ||
        step_count == 0 || (integrator != 0 && integrator != 1) ||
        (mixed_fields != 0 && mixed_fields != 1) ||
        !std::isfinite(remainder_dt_s) || remainder_dt_s < 0.0 ||
        remainder_dt_s >= dt_s ||
        glaser_count > SIZE_MAX / sizeof(StaticGlaserF64)) {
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
    StaticGlaserF64* device_glaser_fields = nullptr;
    unsigned long long* device_invalid_particle = nullptr;
    const std::size_t state_bytes = particle_count * sizeof(double);
    const std::size_t descriptor_bytes =
        glaser_count * sizeof(StaticGlaserF64);

#define TEMBEAM_STATIC_CHECK(operation)     \
    do {                                    \
        status = (operation);               \
        if (status != cudaSuccess) goto end; \
    } while (false)

    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_x, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_y, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_z, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_px, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_py, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_pz, state_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_glaser_fields, descriptor_bytes));
    TEMBEAM_STATIC_CHECK(cudaMalloc(&device_invalid_particle,
                                    sizeof(unsigned long long)));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_x, host_x, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_y, host_y, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_z, host_z, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_px, host_px, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_py, host_py, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_pz, host_pz, state_bytes,
                                    cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_glaser_fields, host_glaser_fields,
                                    descriptor_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(device_invalid_particle,
                                    invalid_particle_index,
                                    sizeof(unsigned long long),
                                    cudaMemcpyHostToDevice));

    {
        const std::size_t block_count_size =
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        if (block_count_size > static_cast<std::size_t>(UINT32_MAX)) {
            status = cudaErrorInvalidConfiguration;
            goto end;
        }
        const dim3 blocks(static_cast<unsigned int>(block_count_size));
        std::uint64_t remaining_steps = step_count;
        while (remaining_steps > 0) {
            const unsigned int launch_steps = remaining_steps > STEPS_PER_LAUNCH
                ? STEPS_PER_LAUNCH
                : static_cast<unsigned int>(remaining_steps);
            status = launch_f64(
                integrator, mixed_fields, blocks, device_x, device_y, device_z,
                device_px, device_py, device_pz, particle_count,
                device_glaser_fields, glaser_count, uniform_electric,
                uniform_magnetic, charge_c, mass_kg, dt_s, launch_steps,
                device_invalid_particle);
            if (status != cudaSuccess) goto end;
            TEMBEAM_STATIC_CHECK(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) goto end;
            remaining_steps -= launch_steps;
        }
        if (remainder_dt_s > 0.0) {
            status = launch_f64(
                integrator, mixed_fields, blocks, device_x, device_y, device_z,
                device_px, device_py, device_pz, particle_count,
                device_glaser_fields, glaser_count, uniform_electric,
                uniform_magnetic, charge_c, mass_kg, remainder_dt_s, 1,
                device_invalid_particle);
            if (status != cudaSuccess) goto end;
            TEMBEAM_STATIC_CHECK(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) goto end;
        }
    }

    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_x, device_x, state_bytes,
                                    cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_y, device_y, state_bytes,
                                    cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_z, device_z, state_bytes,
                                    cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_px, device_px, state_bytes,
                                    cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_py, device_py, state_bytes,
                                    cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK(cudaMemcpy(host_pz, device_pz, state_bytes,
                                    cudaMemcpyDeviceToHost));

end:
    if (device_x != nullptr) cudaFree(device_x);
    if (device_y != nullptr) cudaFree(device_y);
    if (device_z != nullptr) cudaFree(device_z);
    if (device_px != nullptr) cudaFree(device_px);
    if (device_py != nullptr) cudaFree(device_py);
    if (device_pz != nullptr) cudaFree(device_pz);
    if (device_glaser_fields != nullptr) cudaFree(device_glaser_fields);
    if (device_invalid_particle != nullptr) cudaFree(device_invalid_particle);
#undef TEMBEAM_STATIC_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_static_program_f32(
    int device_index,
    std::size_t particle_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    const StaticGlaserF32* host_glaser_fields,
    std::size_t glaser_count,
    const float* uniform_electric,
    const float* uniform_magnetic,
    float charge_c,
    float mass_kg,
    float dt_s,
    std::uint64_t step_count,
    float remainder_dt_s,
    int integrator,
    std::uint64_t* invalid_particle_index) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || host_glaser_fields == nullptr ||
        glaser_count == 0 || uniform_electric == nullptr ||
        uniform_magnetic == nullptr || invalid_particle_index == nullptr ||
        step_count == 0 || (integrator != 0 && integrator != 1) ||
        !std::isfinite(remainder_dt_s) || remainder_dt_s < 0.0f ||
        glaser_count > SIZE_MAX / sizeof(StaticGlaserF32)) {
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
    StaticGlaserF32* device_glaser_fields = nullptr;
    unsigned long long* device_invalid_particle = nullptr;
    const std::size_t state_bytes = particle_count * sizeof(float);
    const std::size_t descriptor_bytes =
        glaser_count * sizeof(StaticGlaserF32);

#define TEMBEAM_STATIC_CHECK_F32(operation) \
    do {                                    \
        status = (operation);               \
        if (status != cudaSuccess) goto end_f32; \
    } while (false)

    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_x, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_y, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_z, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_px, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_py, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_pz, state_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_glaser_fields,
                                        descriptor_bytes));
    TEMBEAM_STATIC_CHECK_F32(cudaMalloc(&device_invalid_particle,
                                        sizeof(unsigned long long)));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_x, host_x, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_y, host_y, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_z, host_z, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_px, host_px, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_py, host_py, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_pz, host_pz, state_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_glaser_fields,
                                        host_glaser_fields, descriptor_bytes,
                                        cudaMemcpyHostToDevice));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(device_invalid_particle,
                                        invalid_particle_index,
                                        sizeof(unsigned long long),
                                        cudaMemcpyHostToDevice));

    {
        const std::size_t block_count_size =
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        if (block_count_size > static_cast<std::size_t>(UINT32_MAX)) {
            status = cudaErrorInvalidConfiguration;
            goto end_f32;
        }
        const dim3 blocks(static_cast<unsigned int>(block_count_size));
        std::uint64_t remaining_steps = step_count;
        while (remaining_steps > 0) {
            const unsigned int launch_steps = remaining_steps > STEPS_PER_LAUNCH
                ? STEPS_PER_LAUNCH
                : static_cast<unsigned int>(remaining_steps);
            status = launch_f32(
                integrator, blocks, device_x, device_y, device_z, device_px,
                device_py, device_pz, particle_count, device_glaser_fields,
                glaser_count, uniform_electric, uniform_magnetic, charge_c,
                mass_kg, dt_s, launch_steps, device_invalid_particle);
            if (status != cudaSuccess) goto end_f32;
            TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) goto end_f32;
            remaining_steps -= launch_steps;
        }
        if (remainder_dt_s > 0.0f) {
            status = launch_f32(
                integrator, blocks, device_x, device_y, device_z, device_px,
                device_py, device_pz, particle_count, device_glaser_fields,
                glaser_count, uniform_electric, uniform_magnetic, charge_c,
                mass_kg, remainder_dt_s, 1, device_invalid_particle);
            if (status != cudaSuccess) goto end_f32;
            TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(
                invalid_particle_index, device_invalid_particle,
                sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            if (*invalid_particle_index != NO_INVALID_PARTICLE) goto end_f32;
        }
    }

    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_x, device_x, state_bytes,
                                        cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_y, device_y, state_bytes,
                                        cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_z, device_z, state_bytes,
                                        cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_px, device_px, state_bytes,
                                        cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_py, device_py, state_bytes,
                                        cudaMemcpyDeviceToHost));
    TEMBEAM_STATIC_CHECK_F32(cudaMemcpy(host_pz, device_pz, state_bytes,
                                        cudaMemcpyDeviceToHost));

end_f32:
    if (device_x != nullptr) cudaFree(device_x);
    if (device_y != nullptr) cudaFree(device_y);
    if (device_z != nullptr) cudaFree(device_z);
    if (device_px != nullptr) cudaFree(device_px);
    if (device_py != nullptr) cudaFree(device_py);
    if (device_pz != nullptr) cudaFree(device_pz);
    if (device_glaser_fields != nullptr) cudaFree(device_glaser_fields);
    if (device_invalid_particle != nullptr) cudaFree(device_invalid_particle);
#undef TEMBEAM_STATIC_CHECK_F32
    return static_cast<int>(status);
}
