#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

constexpr std::uint64_t TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1 = 1;

enum TembeamElectricPhasorFieldStorageV1 : std::uint32_t {
    TEMBEAM_ELECTRIC_PHASOR_FIELD_F32 = 4,
    TEMBEAM_ELECTRIC_PHASOR_FIELD_F64 = 8,
};

enum TembeamElectricPhasorFailureKindV1 : std::uint32_t {
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_NONE = 0,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_POSITION = 1,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_TIME = 2,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_LOCAL_TRANSFORM = 3,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_INTERPOLATION = 4,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_PHASE = 5,
    TEMBEAM_ELECTRIC_PHASOR_FAILURE_OUTPUT = 6,
};

// Canonical host input. Axes, transform, phase data, and incoming fields are
// FP64. The field arrays are flat C-order (nx, ny, nz, 3), are already SI
// peak-scaled global vectors, and are never rotated or scaled by this sampler.
struct TembeamElectricPhasorMapHostDescriptorV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t field_scalar_bytes;
    const double* x;
    const double* y;
    const double* z;
    std::uint64_t nx;
    std::uint64_t ny;
    std::uint64_t nz;
    const double* electric_real_global_xyz;
    const double* electric_imag_global_xyz;
    double rotation_local_to_global[9];
    double translation_global_m[3];
    double frequency_hz;
    double phase_at_reference_rad;
    double reference_time_s;
    std::int32_t phasor_sign;
    std::uint32_t reserved_zero;
};

// Copyable host/device view. All pointers are device pointers. Axes and all
// coordinate/transform/time/phase operations remain FP64 for either explicitly
// selected field storage. `electric_*` point to double or float according to
// field_scalar_bytes.
struct TembeamElectricPhasorMapDeviceViewV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t field_scalar_bytes;
    const double* x;
    const double* y;
    const double* z;
    const void* electric_real_global_xyz;
    const void* electric_imag_global_xyz;
    std::uint64_t nx;
    std::uint64_t ny;
    std::uint64_t nz;
    double rotation_local_to_global[9];
    double translation_global_m[3];
    double frequency_hz;
    double phase_at_reference_rad;
    double reference_time_s;
    std::int32_t phasor_sign;
    std::uint32_t reserved_zero;
};

// Counters are cumulative per owner. map_upload_count is exactly five after a
// successful create (three axes plus real and imaginary component arrays).
// sample_call_count counts submitted sample kernels. Query transfer counts and
// bytes count only cudaMemcpy operations that completed successfully, including
// transfers performed by a numerically failed (Failure.present=1) query.
struct TembeamElectricPhasorMapTelemetryV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t field_scalar_bytes;
    std::uint64_t resident_map_bytes;
    std::uint64_t map_upload_count;
    std::uint64_t sample_call_count;
    std::uint64_t query_upload_count;
    std::uint64_t query_download_count;
    std::uint64_t query_upload_bytes;
    std::uint64_t query_download_bytes;
};

// A numerical failure is returned separately from CUDA status: sample_v1
// returns cudaSuccess, sets present=1 and identifies the deterministic lowest
// full-width sample index. Caller output is not modified in that case.
struct TembeamElectricPhasorFailureV1 {
    std::uint32_t present;
    std::uint32_t kind;
    std::uint64_t sample_index;
};

static_assert(sizeof(TembeamElectricPhasorMapHostDescriptorV1) == 208,
              "electric-phasor host descriptor ABI size changed");
static_assert(alignof(TembeamElectricPhasorMapHostDescriptorV1) == 8,
              "electric-phasor host descriptor ABI alignment changed");
static_assert(sizeof(TembeamElectricPhasorMapDeviceViewV1) == 208,
              "electric-phasor device view ABI size changed");
static_assert(alignof(TembeamElectricPhasorMapDeviceViewV1) == 8,
              "electric-phasor device view ABI alignment changed");
static_assert(sizeof(TembeamElectricPhasorMapTelemetryV1) == 72,
              "electric-phasor telemetry ABI size changed");
static_assert(alignof(TembeamElectricPhasorMapTelemetryV1) == 8,
              "electric-phasor telemetry ABI alignment changed");
static_assert(sizeof(TembeamElectricPhasorFailureV1) == 16,
              "electric-phasor failure ABI size changed");
static_assert(alignof(TembeamElectricPhasorFailureV1) == 8,
              "electric-phasor failure ABI alignment changed");

#ifdef __CUDACC__

__device__ __forceinline__ bool tembeam_electric_phasor_is_finite_v1(double value) {
    return isfinite(value) != 0;
}

__device__ __forceinline__ bool tembeam_electric_phasor_interval_v1(
    const double* axis, std::uint64_t count, double coordinate,
    std::uint64_t* lower, double* fraction) {
    if (coordinate == axis[count - 1]) {
        *lower = count - 2;
        *fraction = 1.0;
        return true;
    }
    std::uint64_t low = 0;
    std::uint64_t high = count - 1;
    while (high - low > 1) {
        const std::uint64_t middle = low + (high - low) / 2;
        if (axis[middle] <= coordinate) low = middle;
        else high = middle;
    }
    const double width = axis[low + 1] - axis[low];
    const double value = (coordinate - axis[low]) / width;
    if (!tembeam_electric_phasor_is_finite_v1(width) || !(width > 0.0) ||
        !tembeam_electric_phasor_is_finite_v1(value)) return false;
    *lower = low;
    *fraction = value;
    return true;
}

template <typename FieldReal>
__device__ __forceinline__ bool tembeam_electric_phasor_interpolate_v1(
    const TembeamElectricPhasorMapDeviceViewV1& map,
    const FieldReal* values, std::uint64_t ix, std::uint64_t iy,
    std::uint64_t iz, double tx, double ty, double tz, double result[3]) {
    result[0] = result[1] = result[2] = 0.0;
    for (unsigned int dx = 0; dx != 2; ++dx) {
        const double wx = dx == 0 ? 1.0 - tx : tx;
        for (unsigned int dy = 0; dy != 2; ++dy) {
            const double wy = dy == 0 ? 1.0 - ty : ty;
            for (unsigned int dz = 0; dz != 2; ++dz) {
                const double wz = dz == 0 ? 1.0 - tz : tz;
                const double weight = (wx * wy) * wz;
                const std::uint64_t node =
                    (((ix + dx) * map.ny + (iy + dy)) * map.nz + (iz + dz));
                const std::uint64_t base = node * 3;
                for (unsigned int component = 0; component != 3; ++component) {
                    const double contribution =
                        weight * static_cast<double>(values[base + component]);
                    const double accumulated = result[component] + contribution;
                    if (!tembeam_electric_phasor_is_finite_v1(weight) ||
                        !tembeam_electric_phasor_is_finite_v1(contribution) ||
                        !tembeam_electric_phasor_is_finite_v1(accumulated)) return false;
                    result[component] = accumulated;
                }
            }
        }
    }
    return true;
}

// Reusable device sampler for the eventual native pusher. Finite points outside
// the exact closed local bounds succeed with E=(0,0,0). B is exactly zero by
// contract and therefore has no output. On false, failure_kind is nonzero and
// electric_xyz must be ignored.
__device__ __forceinline__ bool tembeam_electric_phasor_sample_device_v1(
    const TembeamElectricPhasorMapDeviceViewV1& map,
    const double global_position_m[3], double time_s,
    double electric_xyz[3], std::uint32_t* failure_kind) {
    *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_NONE;
    if (!tembeam_electric_phasor_is_finite_v1(global_position_m[0]) ||
        !tembeam_electric_phasor_is_finite_v1(global_position_m[1]) ||
        !tembeam_electric_phasor_is_finite_v1(global_position_m[2])) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_POSITION;
        return false;
    }
    if (!tembeam_electric_phasor_is_finite_v1(time_s)) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_TIME;
        return false;
    }
    const double shifted[3] = {
        global_position_m[0] - map.translation_global_m[0],
        global_position_m[1] - map.translation_global_m[1],
        global_position_m[2] - map.translation_global_m[2],
    };
    double local[3];
    for (unsigned int column = 0; column != 3; ++column) {
        local[column] =
            map.rotation_local_to_global[column] * shifted[0] +
            map.rotation_local_to_global[3 + column] * shifted[1] +
            map.rotation_local_to_global[6 + column] * shifted[2];
        if (!tembeam_electric_phasor_is_finite_v1(shifted[column]) ||
            !tembeam_electric_phasor_is_finite_v1(local[column])) {
            *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_LOCAL_TRANSFORM;
            return false;
        }
    }
    if (local[0] < map.x[0] || local[0] > map.x[map.nx - 1] ||
        local[1] < map.y[0] || local[1] > map.y[map.ny - 1] ||
        local[2] < map.z[0] || local[2] > map.z[map.nz - 1]) {
        electric_xyz[0] = electric_xyz[1] = electric_xyz[2] = 0.0;
        return true;
    }
    std::uint64_t ix, iy, iz;
    double tx, ty, tz;
    if (!tembeam_electric_phasor_interval_v1(map.x, map.nx, local[0], &ix, &tx) ||
        !tembeam_electric_phasor_interval_v1(map.y, map.ny, local[1], &iy, &ty) ||
        !tembeam_electric_phasor_interval_v1(map.z, map.nz, local[2], &iz, &tz)) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_INTERPOLATION;
        return false;
    }
    double real[3], imaginary[3];
    bool interpolation_ok;
    if (map.field_scalar_bytes == TEMBEAM_ELECTRIC_PHASOR_FIELD_F64) {
        interpolation_ok = tembeam_electric_phasor_interpolate_v1(
            map, static_cast<const double*>(map.electric_real_global_xyz),
            ix, iy, iz, tx, ty, tz, real) &&
            tembeam_electric_phasor_interpolate_v1(
                map, static_cast<const double*>(map.electric_imag_global_xyz),
                ix, iy, iz, tx, ty, tz, imaginary);
    } else {
        interpolation_ok = tembeam_electric_phasor_interpolate_v1(
            map, static_cast<const float*>(map.electric_real_global_xyz),
            ix, iy, iz, tx, ty, tz, real) &&
            tembeam_electric_phasor_interpolate_v1(
                map, static_cast<const float*>(map.electric_imag_global_xyz),
                ix, iy, iz, tx, ty, tz, imaginary);
    }
    if (!interpolation_ok) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_INTERPOLATION;
        return false;
    }
    constexpr double TWO_PI = 6.283185307179586476925286766559005768;
    const double relative_time = time_s - map.reference_time_s;
    const double phase_advance =
        static_cast<double>(map.phasor_sign) * TWO_PI * map.frequency_hz * relative_time;
    const double theta = map.phase_at_reference_rad + phase_advance;
    if (!tembeam_electric_phasor_is_finite_v1(relative_time) ||
        !tembeam_electric_phasor_is_finite_v1(phase_advance) ||
        !tembeam_electric_phasor_is_finite_v1(theta)) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_PHASE;
        return false;
    }
    const double cosine = cos(theta);
    const double sine = sin(theta);
    if (!tembeam_electric_phasor_is_finite_v1(cosine) ||
        !tembeam_electric_phasor_is_finite_v1(sine)) {
        *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_PHASE;
        return false;
    }
    for (unsigned int component = 0; component != 3; ++component) {
        electric_xyz[component] =
            real[component] * cosine - imaginary[component] * sine;
        if (!tembeam_electric_phasor_is_finite_v1(electric_xyz[component])) {
            *failure_kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_OUTPUT;
            return false;
        }
    }
    return true;
}

#endif  // __CUDACC__

extern "C" int tembeam_cuda_electric_phasor_map_create_v1(
    const TembeamElectricPhasorMapHostDescriptorV1* descriptor,
    void** owner,
    TembeamElectricPhasorMapTelemetryV1* telemetry);

extern "C" int tembeam_cuda_electric_phasor_map_sample_v1(
    void* owner,
    const double* positions_xyz,
    const double* times_s,
    std::uint64_t sample_count,
    double* electric_xyz,
    TembeamElectricPhasorFailureV1* failure,
    TembeamElectricPhasorMapTelemetryV1* telemetry);

extern "C" int tembeam_cuda_electric_phasor_map_device_view_v1(
    const void* owner,
    TembeamElectricPhasorMapDeviceViewV1* view);

// Every call with a valid owner consumes it, even if device selection or a
// cudaFree reports an error. Callers must clear their unique handle before the
// call and must never retry or reuse it.
extern "C" int tembeam_cuda_electric_phasor_map_close_v1(void* owner);
