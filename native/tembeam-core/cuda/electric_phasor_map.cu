#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#include "electric_phasor_map_contract.cuh"

namespace {

constexpr std::uint64_t OWNER_MAGIC = 0x54454d5048415331ULL;  // "TEMPHAS1"
constexpr unsigned int THREADS_PER_BLOCK = 256;
constexpr double ROTATION_TOLERANCE = 2.0e-15;

struct ElectricPhasorMapOwnerV1 {
    std::uint64_t magic;
    unsigned int maximum_grid_x;
    TembeamElectricPhasorMapDeviceViewV1 view;
    TembeamElectricPhasorMapTelemetryV1 telemetry;
};

bool checked_multiply(
    std::size_t left, std::size_t right, std::size_t* result) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left)
        return false;
    *result = left * right;
    return true;
}

bool checked_add(
    std::size_t left, std::size_t right, std::size_t* result) {
    if (right > std::numeric_limits<std::size_t>::max() - left) return false;
    *result = left + right;
    return true;
}

bool checked_u64_add(
    std::uint64_t left, std::uint64_t right, std::uint64_t* result) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) return false;
    *result = left + right;
    return true;
}

bool u64_to_size(std::uint64_t value, std::size_t* result) {
    if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())) return false;
    *result = static_cast<std::size_t>(value);
    return true;
}

bool finite_strict_axis(const double* axis, std::size_t count) {
    if (!axis || count < 2 || !std::isfinite(axis[0])) return false;
    for (std::size_t index = 1; index < count; ++index) {
        if (!std::isfinite(axis[index]) || !(axis[index] > axis[index - 1]) ||
            !std::isfinite(axis[index] - axis[index - 1]))
            return false;
    }
    return true;
}

bool valid_rotation(const double rotation[9]) {
    for (unsigned int index = 0; index != 9; ++index)
        if (!std::isfinite(rotation[index])) return false;
    for (unsigned int left = 0; left != 3; ++left) {
        for (unsigned int right = 0; right != 3; ++right) {
            const double dot =
                rotation[left] * rotation[right] +
                rotation[3 + left] * rotation[3 + right] +
                rotation[6 + left] * rotation[6 + right];
            const double expected = left == right ? 1.0 : 0.0;
            if (!std::isfinite(dot) ||
                std::fabs(dot - expected) > ROTATION_TOLERANCE) return false;
        }
    }
    const double determinant =
        rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7]) -
        rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6]) +
        rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
    return std::isfinite(determinant) &&
        std::fabs(determinant - 1.0) <= ROTATION_TOLERANCE;
}

void clear_failure(TembeamElectricPhasorFailureV1* failure) {
    if (!failure) return;
    failure->present = 0;
    failure->kind = TEMBEAM_ELECTRIC_PHASOR_FAILURE_NONE;
    failure->sample_index = 0;
}

cudaError_t free_device_pointer(void* pointer, cudaError_t first_error) {
    if (!pointer) return first_error;
    const cudaError_t cleanup_status = cudaFree(pointer);
    return first_error == cudaSuccess ? cleanup_status : first_error;
}

cudaError_t release_map_allocations(
    ElectricPhasorMapOwnerV1* owner, cudaError_t first_error) {
    if (!owner) return first_error;
    first_error = free_device_pointer(
        const_cast<double*>(owner->view.x), first_error);
    first_error = free_device_pointer(
        const_cast<double*>(owner->view.y), first_error);
    first_error = free_device_pointer(
        const_cast<double*>(owner->view.z), first_error);
    first_error = free_device_pointer(
        const_cast<void*>(owner->view.electric_real_global_xyz), first_error);
    first_error = free_device_pointer(
        const_cast<void*>(owner->view.electric_imag_global_xyz), first_error);
    owner->view.x = nullptr;
    owner->view.y = nullptr;
    owner->view.z = nullptr;
    owner->view.electric_real_global_xyz = nullptr;
    owner->view.electric_imag_global_xyz = nullptr;
    return first_error;
}

cudaError_t allocate_device(void** output, std::size_t bytes) {
    *output = nullptr;
    return cudaMalloc(output, bytes);
}

template <typename T>
cudaError_t allocate_device_typed(T** output, std::size_t bytes) {
    return allocate_device(reinterpret_cast<void**>(output), bytes);
}

__global__ void sample_electric_phasor_map_v1(
    TembeamElectricPhasorMapDeviceViewV1 map,
    const double* positions_xyz,
    const double* times_s,
    std::uint64_t sample_count,
    double* electric_xyz,
    std::uint32_t* failure_kinds) {
    const std::uint64_t first =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride =
        static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = first; index < sample_count; index += stride) {
        double result[3];
        std::uint32_t failure_kind;
        const bool ok = tembeam_electric_phasor_sample_device_v1(
            map, positions_xyz + index * 3, times_s[index], result,
            &failure_kind);
        failure_kinds[index] = failure_kind;
        if (ok) {
            electric_xyz[index * 3] = result[0];
            electric_xyz[index * 3 + 1] = result[1];
            electric_xyz[index * 3 + 2] = result[2];
        }
    }
}

bool valid_owner(const ElectricPhasorMapOwnerV1* owner) {
    return owner && owner->magic == OWNER_MAGIC &&
        owner->view.abi_version == TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1;
}

}  // namespace

extern "C" int tembeam_cuda_electric_phasor_map_create_v1(
    const TembeamElectricPhasorMapHostDescriptorV1* descriptor,
    void** output_owner,
    TembeamElectricPhasorMapTelemetryV1* output_telemetry) {
    if (output_owner) *output_owner = nullptr;
    if (output_telemetry) std::memset(output_telemetry, 0, sizeof(*output_telemetry));
    if (!descriptor || !output_owner || !output_telemetry ||
        descriptor->abi_version != TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1 ||
        descriptor->reserved_zero != 0 ||
        (descriptor->field_scalar_bytes != TEMBEAM_ELECTRIC_PHASOR_FIELD_F64 &&
         descriptor->field_scalar_bytes != TEMBEAM_ELECTRIC_PHASOR_FIELD_F32) ||
        !descriptor->x || !descriptor->y || !descriptor->z ||
        !descriptor->electric_real_global_xyz ||
        !descriptor->electric_imag_global_xyz ||
        descriptor->phasor_sign != -1 && descriptor->phasor_sign != 1 ||
        !std::isfinite(descriptor->frequency_hz) ||
        !(descriptor->frequency_hz > 0.0) ||
        !std::isfinite(descriptor->phase_at_reference_rad) ||
        !std::isfinite(descriptor->reference_time_s)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    std::size_t nx, ny, nz;
    std::size_t xy, node_count, component_count;
    std::size_t x_bytes, y_bytes, z_bytes, field_bytes;
    std::size_t resident_bytes, partial_resident_bytes;
    if (!u64_to_size(descriptor->nx, &nx) ||
        !u64_to_size(descriptor->ny, &ny) ||
        !u64_to_size(descriptor->nz, &nz) ||
        !checked_multiply(nx, ny, &xy) ||
        !checked_multiply(xy, nz, &node_count) ||
        !checked_multiply(node_count, 3, &component_count) ||
        !checked_multiply(nx, sizeof(double), &x_bytes) ||
        !checked_multiply(ny, sizeof(double), &y_bytes) ||
        !checked_multiply(nz, sizeof(double), &z_bytes) ||
        !checked_multiply(
            component_count,
            static_cast<std::size_t>(descriptor->field_scalar_bytes),
            &field_bytes) ||
        !checked_add(x_bytes, y_bytes, &partial_resident_bytes) ||
        !checked_add(partial_resident_bytes, z_bytes, &partial_resident_bytes) ||
        !checked_add(partial_resident_bytes, field_bytes, &partial_resident_bytes) ||
        !checked_add(partial_resident_bytes, field_bytes, &resident_bytes) ||
        nx < 2 || ny < 2 || nz < 2 ||
        !finite_strict_axis(descriptor->x, nx) ||
        !finite_strict_axis(descriptor->y, ny) ||
        !finite_strict_axis(descriptor->z, nz)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!valid_rotation(descriptor->rotation_local_to_global))
        return static_cast<int>(cudaErrorInvalidValue);
    for (double value : descriptor->translation_global_m)
        if (!std::isfinite(value)) return static_cast<int>(cudaErrorInvalidValue);

    // Validate every canonical row before any optional field quantization or
    // CUDA allocation. There is deliberately no configured grid-size quota.
    for (std::size_t index = 0; index < component_count; ++index) {
        if (!std::isfinite(descriptor->electric_real_global_xyz[index]) ||
            !std::isfinite(descriptor->electric_imag_global_xyz[index]))
            return static_cast<int>(cudaErrorInvalidValue);
    }

    float* quantized_real = nullptr;
    float* quantized_imag = nullptr;
    if (descriptor->field_scalar_bytes == TEMBEAM_ELECTRIC_PHASOR_FIELD_F32) {
        quantized_real = new (std::nothrow) float[component_count];
        quantized_imag = new (std::nothrow) float[component_count];
        if (!quantized_real || !quantized_imag) {
            delete[] quantized_real;
            delete[] quantized_imag;
            return static_cast<int>(cudaErrorMemoryAllocation);
        }
        for (std::size_t index = 0; index < component_count; ++index) {
            quantized_real[index] =
                static_cast<float>(descriptor->electric_real_global_xyz[index]);
            quantized_imag[index] =
                static_cast<float>(descriptor->electric_imag_global_xyz[index]);
            if (!std::isfinite(quantized_real[index]) ||
                !std::isfinite(quantized_imag[index])) {
                delete[] quantized_real;
                delete[] quantized_imag;
                return static_cast<int>(cudaErrorInvalidValue);
            }
        }
    }

    cudaError_t status = cudaSetDevice(descriptor->device_index);
    if (status != cudaSuccess) {
        delete[] quantized_real;
        delete[] quantized_imag;
        return static_cast<int>(status);
    }
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, descriptor->device_index);
    if (status != cudaSuccess) {
        delete[] quantized_real;
        delete[] quantized_imag;
        return static_cast<int>(status);
    }

    auto* owner = new (std::nothrow) ElectricPhasorMapOwnerV1{};
    if (!owner) {
        delete[] quantized_real;
        delete[] quantized_imag;
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    owner->magic = OWNER_MAGIC;
    owner->maximum_grid_x = static_cast<unsigned int>(properties.maxGridSize[0]);
    owner->view.abi_version = TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1;
    owner->view.device_index = descriptor->device_index;
    owner->view.field_scalar_bytes = descriptor->field_scalar_bytes;
    owner->view.nx = descriptor->nx;
    owner->view.ny = descriptor->ny;
    owner->view.nz = descriptor->nz;
    std::memcpy(
        owner->view.rotation_local_to_global,
        descriptor->rotation_local_to_global,
        sizeof(owner->view.rotation_local_to_global));
    std::memcpy(
        owner->view.translation_global_m, descriptor->translation_global_m,
        sizeof(owner->view.translation_global_m));
    owner->view.frequency_hz = descriptor->frequency_hz;
    owner->view.phase_at_reference_rad = descriptor->phase_at_reference_rad;
    owner->view.reference_time_s = descriptor->reference_time_s;
    owner->view.phasor_sign = descriptor->phasor_sign;
    owner->view.reserved_zero = 0;
    owner->telemetry.abi_version = TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1;
    owner->telemetry.device_index = descriptor->device_index;
    owner->telemetry.field_scalar_bytes = descriptor->field_scalar_bytes;
    owner->telemetry.resident_map_bytes = static_cast<std::uint64_t>(resident_bytes);

#define TEMBEAM_CREATE_CHECK(operation) \
    do { status = (operation); if (status != cudaSuccess) goto create_failure; } while (false)
    TEMBEAM_CREATE_CHECK(allocate_device_typed(
        const_cast<double**>(&owner->view.x), x_bytes));
    TEMBEAM_CREATE_CHECK(allocate_device_typed(
        const_cast<double**>(&owner->view.y), y_bytes));
    TEMBEAM_CREATE_CHECK(allocate_device_typed(
        const_cast<double**>(&owner->view.z), z_bytes));
    TEMBEAM_CREATE_CHECK(allocate_device(
        const_cast<void**>(&owner->view.electric_real_global_xyz), field_bytes));
    TEMBEAM_CREATE_CHECK(allocate_device(
        const_cast<void**>(&owner->view.electric_imag_global_xyz), field_bytes));

#define TEMBEAM_MAP_UPLOAD(destination, source, bytes) \
    do { \
        TEMBEAM_CREATE_CHECK(cudaMemcpy( \
            (destination), (source), (bytes), cudaMemcpyHostToDevice)); \
        ++owner->telemetry.map_upload_count; \
    } while (false)
    TEMBEAM_MAP_UPLOAD(const_cast<double*>(owner->view.x), descriptor->x, x_bytes);
    TEMBEAM_MAP_UPLOAD(const_cast<double*>(owner->view.y), descriptor->y, y_bytes);
    TEMBEAM_MAP_UPLOAD(const_cast<double*>(owner->view.z), descriptor->z, z_bytes);
    if (descriptor->field_scalar_bytes == TEMBEAM_ELECTRIC_PHASOR_FIELD_F64) {
        TEMBEAM_MAP_UPLOAD(
            const_cast<void*>(owner->view.electric_real_global_xyz),
            descriptor->electric_real_global_xyz, field_bytes);
        TEMBEAM_MAP_UPLOAD(
            const_cast<void*>(owner->view.electric_imag_global_xyz),
            descriptor->electric_imag_global_xyz, field_bytes);
    } else {
        TEMBEAM_MAP_UPLOAD(
            const_cast<void*>(owner->view.electric_real_global_xyz),
            quantized_real, field_bytes);
        TEMBEAM_MAP_UPLOAD(
            const_cast<void*>(owner->view.electric_imag_global_xyz),
            quantized_imag, field_bytes);
    }
#undef TEMBEAM_MAP_UPLOAD
#undef TEMBEAM_CREATE_CHECK

    delete[] quantized_real;
    delete[] quantized_imag;
    *output_telemetry = owner->telemetry;
    *output_owner = owner;
    return static_cast<int>(cudaSuccess);

create_failure:
#undef TEMBEAM_MAP_UPLOAD
#undef TEMBEAM_CREATE_CHECK
    delete[] quantized_real;
    delete[] quantized_imag;
    // Always attempt the entire rollback and retain the allocation/upload error
    // even if a later cudaFree also reports an error.
    status = release_map_allocations(owner, status);
    owner->magic = 0;
    delete owner;
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_electric_phasor_map_sample_v1(
    void* opaque_owner,
    const double* positions_xyz,
    const double* times_s,
    std::uint64_t sample_count,
    double* electric_xyz,
    TembeamElectricPhasorFailureV1* failure,
    TembeamElectricPhasorMapTelemetryV1* output_telemetry) {
    clear_failure(failure);
    auto* owner = static_cast<ElectricPhasorMapOwnerV1*>(opaque_owner);
    if (!valid_owner(owner) || !failure || !output_telemetry ||
        (sample_count != 0 && (!positions_xyz || !times_s || !electric_xyz)))
        return static_cast<int>(cudaErrorInvalidValue);
    *output_telemetry = owner->telemetry;
    if (sample_count == 0) return static_cast<int>(cudaSuccess);

    std::size_t count, position_elements, position_bytes, time_bytes, kind_bytes;
    std::uint64_t next_counter;
    if (!u64_to_size(sample_count, &count) ||
        !checked_multiply(count, 3, &position_elements) ||
        !checked_multiply(position_elements, sizeof(double), &position_bytes) ||
        !checked_multiply(count, sizeof(double), &time_bytes) ||
        !checked_multiply(count, sizeof(std::uint32_t), &kind_bytes) ||
        !checked_u64_add(owner->telemetry.sample_call_count, 1, &next_counter) ||
        owner->telemetry.query_upload_count >
            std::numeric_limits<std::uint64_t>::max() - 2 ||
        owner->telemetry.query_download_count >
            std::numeric_limits<std::uint64_t>::max() - 2 ||
        owner->telemetry.query_upload_bytes >
            std::numeric_limits<std::uint64_t>::max() - position_bytes ||
        owner->telemetry.query_upload_bytes + position_bytes >
            std::numeric_limits<std::uint64_t>::max() - time_bytes ||
        owner->telemetry.query_download_bytes >
            std::numeric_limits<std::uint64_t>::max() - kind_bytes ||
        owner->telemetry.query_download_bytes + kind_bytes >
            std::numeric_limits<std::uint64_t>::max() - position_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(owner->view.device_index);
    if (status != cudaSuccess) return static_cast<int>(status);
    double* device_positions = nullptr;
    double* device_times = nullptr;
    double* device_output = nullptr;
    std::uint32_t* device_failure_kinds = nullptr;
    std::uint32_t* host_failure_kinds = new (std::nothrow) std::uint32_t[count];
    double* host_output = nullptr;
    bool output_ready_to_publish = false;
    if (!host_failure_kinds) return static_cast<int>(cudaErrorMemoryAllocation);

#define TEMBEAM_SAMPLE_CHECK(operation) \
    do { status = (operation); if (status != cudaSuccess) goto sample_cleanup; } while (false)
    TEMBEAM_SAMPLE_CHECK(allocate_device_typed(&device_positions, position_bytes));
    TEMBEAM_SAMPLE_CHECK(allocate_device_typed(&device_times, time_bytes));
    TEMBEAM_SAMPLE_CHECK(allocate_device_typed(&device_output, position_bytes));
    TEMBEAM_SAMPLE_CHECK(allocate_device_typed(&device_failure_kinds, kind_bytes));
    TEMBEAM_SAMPLE_CHECK(cudaMemcpy(
        device_positions, positions_xyz, position_bytes, cudaMemcpyHostToDevice));
    ++owner->telemetry.query_upload_count;
    owner->telemetry.query_upload_bytes += position_bytes;
    TEMBEAM_SAMPLE_CHECK(cudaMemcpy(
        device_times, times_s, time_bytes, cudaMemcpyHostToDevice));
    ++owner->telemetry.query_upload_count;
    owner->telemetry.query_upload_bytes += time_bytes;
    TEMBEAM_SAMPLE_CHECK(cudaMemset(device_failure_kinds, 0, kind_bytes));
    {
        const std::uint64_t desired_blocks =
            1 + (sample_count - 1) / THREADS_PER_BLOCK;
        const unsigned int blocks = static_cast<unsigned int>(
            desired_blocks < owner->maximum_grid_x
                ? desired_blocks
                : owner->maximum_grid_x);
        if (blocks == 0) {
            status = cudaErrorInvalidConfiguration;
            goto sample_cleanup;
        }
        sample_electric_phasor_map_v1<<<blocks, THREADS_PER_BLOCK>>>(
            owner->view, device_positions, device_times, sample_count,
            device_output, device_failure_kinds);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto sample_cleanup;
        owner->telemetry.sample_call_count = next_counter;
    }
    TEMBEAM_SAMPLE_CHECK(cudaMemcpy(
        host_failure_kinds, device_failure_kinds, kind_bytes,
        cudaMemcpyDeviceToHost));
    ++owner->telemetry.query_download_count;
    owner->telemetry.query_download_bytes += kind_bytes;
    for (std::size_t index = 0; index < count; ++index) {
        if (host_failure_kinds[index] != TEMBEAM_ELECTRIC_PHASOR_FAILURE_NONE) {
            failure->present = 1;
            failure->kind = host_failure_kinds[index];
            failure->sample_index = static_cast<std::uint64_t>(index);
            goto sample_cleanup;
        }
    }
    host_output = new (std::nothrow) double[position_elements];
    if (!host_output) {
        status = cudaErrorMemoryAllocation;
        goto sample_cleanup;
    }
    TEMBEAM_SAMPLE_CHECK(cudaMemcpy(
        host_output, device_output, position_bytes, cudaMemcpyDeviceToHost));
    ++owner->telemetry.query_download_count;
    owner->telemetry.query_download_bytes += position_bytes;
    output_ready_to_publish = true;

sample_cleanup:
#undef TEMBEAM_SAMPLE_CHECK
    delete[] host_failure_kinds;
    status = free_device_pointer(device_positions, status);
    status = free_device_pointer(device_times, status);
    status = free_device_pointer(device_output, status);
    status = free_device_pointer(device_failure_kinds, status);
    if (status == cudaSuccess && failure->present == 0 && output_ready_to_publish)
        std::memcpy(electric_xyz, host_output, position_bytes);
    delete[] host_output;
    *output_telemetry = owner->telemetry;
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_electric_phasor_map_device_view_v1(
    const void* opaque_owner,
    TembeamElectricPhasorMapDeviceViewV1* output_view) {
    const auto* owner = static_cast<const ElectricPhasorMapOwnerV1*>(opaque_owner);
    if (!valid_owner(owner) || !output_view)
        return static_cast<int>(cudaErrorInvalidValue);
    const cudaError_t status = cudaSetDevice(owner->view.device_index);
    if (status != cudaSuccess) return static_cast<int>(status);
    *output_view = owner->view;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_electric_phasor_map_close_v1(void* opaque_owner) {
    auto* owner = static_cast<ElectricPhasorMapOwnerV1*>(opaque_owner);
    if (!valid_owner(owner)) return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t status = cudaSetDevice(owner->view.device_index);
    // A valid close is consuming. Even if selecting the recorded device fails,
    // attempt every release and preserve that first error for the caller.
    status = release_map_allocations(owner, status);
    owner->magic = 0;
    delete owner;
    return static_cast<int>(status);
}
