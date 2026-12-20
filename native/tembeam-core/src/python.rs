use pyo3::exceptions::{PyFloatingPointError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use crate::core::{
    run_glaser_cpu_with_precision, run_uniform_cpu_with_precision, EnergySummary,
    GlaserMagneticField, Integrator, ParticleBatch, Precision, SimulationConfig, SimulationError,
    SimulationOutcome, UniformFields,
};
use crate::map::{
    run_rectilinear_map_cpu_with_precision, MapOutOfBoundsPolicy, RectilinearFieldMap,
};
use crate::prepared_v2::{
    PreparedStaticFieldProgramV2, PreparedStaticFieldProgramV2Info,
    PREPARED_STATIC_FIELD_PROGRAM_V2_CONTRACT_VERSION,
};
use crate::program::{
    run_static_field_program_cpu_with_remainder, StaticFieldProgram,
    STATIC_FIELD_PROGRAM_ABI_VERSION,
};
use crate::program_v2::{
    run_static_field_program_v2_cpu_with_precision, CartesianAxis, MagneticMultipoleField,
    ParallelPlateGapField, StaticFieldProgramV2, StaticFieldTermV2,
    STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
};
use crate::program_v3::{
    rectilinear_map_encoded_sha256, rectilinear_map_source_sha256, StaticFieldProgramV3,
    StaticFieldTermV3, STATIC_FIELD_PROGRAM_V3_ABI_VERSION, STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES,
    STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT, STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT,
};
use crate::run_rectilinear_map_cuda_with_precision;
use crate::transport_session::{
    NativeTransportEvent, NativeTransportObservationPlane, NativeTransportSession,
    NativeTransportSessionBackend, NativeTransportSessionDescriptor, NativeTransportSessionInfo,
    NativeTransportSessionState, NATIVE_TRANSPORT_SESSION_VERSION,
};
use crate::transport_session_v2::{
    NativeTransportApertureOutcomeV2, NativeTransportAperturePolicyV2,
    NativeTransportApertureShapeV2, NativeTransportApertureV2, NativeTransportCrossingDirectionV2,
    NativeTransportEventKindV2, NativeTransportEventLocalizationV2, NativeTransportEventV2,
    NativeTransportParticleStatusV2, NativeTransportSessionV2, NativeTransportSessionV2Descriptor,
    NativeTransportSessionV2FailureKind, NativeTransportSessionV2Info,
    NativeTransportSessionV2State, NativeTransportSessionV3, NativeTransportSessionV3Descriptor,
    NativeTransportSessionV3Info, NativeTransportTrackingDomainAxisV2,
    NativeTransportTrackingDomainPolicyV2, NativeTransportTrackingDomainShapeV2,
    NativeTransportTrackingDomainV2, NATIVE_TRANSPORT_SESSION_V2_LOCALIZATION_CONTRACT,
    NATIVE_TRANSPORT_SESSION_V2_VERSION, NATIVE_TRANSPORT_SESSION_V3_VERSION,
};
use crate::{
    cuda_device_count, run_glaser_cuda_with_precision,
    run_static_field_program_cuda_with_precision, run_static_field_program_v2_cuda_with_precision,
    run_uniform_cuda_with_precision,
};

type PyGlaserField = (f64, (f64, f64, f64), f64, f64, (f64, f64));

const STATIC_FIELD_PROGRAM_V2_DESCRIPTOR_VERSION: &str = "tembeam.native_static_field_program.v2";
const STATIC_FIELD_PROGRAM_V3_DESCRIPTOR_VERSION: &str = "tembeam.native_static_field_program.v3";

const STATIC_FIELD_PROGRAM_V2_ROOT_KEYS: &[&str] = &[
    "descriptor_version",
    "abi_version",
    "coordinate_convention",
    "field_coordinate_frame",
    "component_transform_field_effect",
    "time_semantics",
    "sampling_semantics",
    "superposition_semantics",
    "validity_semantics",
    "gap_support_semantics",
    "multipole_support_semantics",
    "descriptor_numeric_semantics",
    "response_model_semantics",
    "source_field_order",
    "opcodes",
    "payload_sha256",
];

struct ParsedStaticFieldProgramV2 {
    program: StaticFieldProgramV2,
    descriptor_version: String,
    payload_sha256: String,
    opcode_order: Vec<String>,
    source_field_names: Vec<String>,
    uniform_count: usize,
    glaser_count: usize,
    gap_count: usize,
    multipole_count: usize,
}

pub(crate) struct ParsedStaticFieldProgramV3 {
    pub(crate) program: StaticFieldProgramV3,
    descriptor_version: String,
    pub(crate) source_content_sha256: String,
    opcode_order: Vec<String>,
    source_field_names: Vec<String>,
    typed_counts: [usize; 5],
    map_source_sha256: Vec<String>,
}

#[derive(Clone)]
struct PreparedV2Attestation {
    descriptor_version: String,
    payload_sha256: String,
    opcode_order: Vec<String>,
    source_field_names: Vec<String>,
    typed_counts: [usize; 4],
    backend_requested: String,
    precision: Precision,
    integrator: Integrator,
    device_index: usize,
}

#[derive(Clone)]
struct PreparedV3Attestation {
    descriptor_version: String,
    source_content_sha256: String,
    opcode_order: Vec<String>,
    source_field_names: Vec<String>,
    typed_counts: [usize; 5],
    map_source_sha256: Vec<String>,
    map_encoded_sha256: Vec<String>,
    backend_requested: String,
    precision: Precision,
    integrator: Integrator,
    device_index: usize,
}

#[pyclass(module = "tembeam_core", name = "PreparedStaticFieldProgramV2")]
struct PyPreparedStaticFieldProgramV2 {
    inner: Arc<Mutex<PreparedStaticFieldProgramV2>>,
    attestation: PreparedV2Attestation,
}

#[pyclass(module = "tembeam_core", name = "NativeTransportSessionV1")]
struct PyNativeTransportSessionV1 {
    inner: Arc<Mutex<NativeTransportSession>>,
    attestation: PreparedV2Attestation,
    precision_defaulted: bool,
    observation_planes: Vec<NativeTransportObservationPlane>,
    event_capacity: usize,
}

#[pyclass(module = "tembeam_core", name = "NativeTransportSessionV2")]
struct PyNativeTransportSessionV2 {
    inner: Arc<Mutex<NativeTransportSessionV2>>,
    attestation: PreparedV2Attestation,
    precision_defaulted: bool,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    event_capacity: usize,
}

#[pyclass(module = "tembeam_core", name = "NativeTransportSessionV3")]
struct PyNativeTransportSessionV3 {
    inner: Arc<Mutex<NativeTransportSessionV3>>,
    attestation: PreparedV3Attestation,
    precision_defaulted: bool,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    event_capacity: usize,
}

fn required_item<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("{context} is missing required key `{key}`")))
}

fn require_exact_keys(dict: &Bound<'_, PyDict>, expected: &[&str], context: &str) -> PyResult<()> {
    if dict.len() != expected.len() {
        return Err(PyValueError::new_err(format!(
            "{context} requires exactly keys {:?}",
            expected
        )));
    }
    for (key, _) in dict.iter() {
        if !key.is_instance_of::<PyString>() {
            return Err(PyValueError::new_err(format!(
                "{context} keys must be strings"
            )));
        }
        let key = key.extract::<String>()?;
        if !expected.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{context} contains unsupported key `{key}`"
            )));
        }
    }
    for key in expected {
        required_item(dict, key, context)?;
    }
    Ok(())
}

fn extract_string(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<String> {
    let item = required_item(dict, key, context)?;
    if !item.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be a string"
        )));
    }
    item.extract::<String>()
}

fn extract_nonempty_string(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<String> {
    let value = extract_string(dict, key, context)?;
    if value.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must not be empty"
        )));
    }
    Ok(value)
}

fn require_literal(
    dict: &Bound<'_, PyDict>,
    key: &str,
    expected: &str,
    context: &str,
) -> PyResult<()> {
    let value = extract_string(dict, key, context)?;
    if value != expected {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be `{expected}`, got `{value}`"
        )));
    }
    Ok(())
}

fn extract_false(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<()> {
    let item = required_item(dict, key, context)?;
    if !item.is_instance_of::<PyBool>() || item.extract::<bool>()? {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be the boolean false"
        )));
    }
    Ok(())
}

fn extract_u64(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<u64> {
    let item = required_item(dict, key, context)?;
    if !item.is_instance_of::<PyInt>() || item.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be a non-boolean integer"
        )));
    }
    item.extract::<u64>().map_err(|_| {
        PyValueError::new_err(format!(
            "{context}.{key} must be a nonnegative integer representable as u64"
        ))
    })
}

fn extract_usize(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<usize> {
    usize::try_from(extract_u64(dict, key, context)?).map_err(|_| {
        PyValueError::new_err(format!(
            "{context}.{key} exceeds this platform's index range"
        ))
    })
}

fn extract_u32(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<u32> {
    u32::try_from(extract_u64(dict, key, context)?).map_err(|_| {
        PyValueError::new_err(format!(
            "{context}.{key} exceeds the ABI-v2 unsigned-32-bit range"
        ))
    })
}

fn extract_f64(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<f64> {
    let item = required_item(dict, key, context)?;
    if !item.is_instance_of::<PyFloat>() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be a binary64 Python float"
        )));
    }
    let value = item.extract::<f64>()?;
    if !value.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must be finite"
        )));
    }
    if value == 0.0 && value.is_sign_negative() {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} uses noncanonical signed zero"
        )));
    }
    Ok(value)
}

fn extract_f64_list<const N: usize>(
    dict: &Bound<'_, PyDict>,
    key: &str,
    context: &str,
) -> PyResult<[f64; N]> {
    let item = required_item(dict, key, context)?;
    let values = item.downcast::<PyList>().map_err(|_| {
        PyValueError::new_err(format!(
            "{context}.{key} must be a JSON array of length {N}"
        ))
    })?;
    if values.len() != N {
        return Err(PyValueError::new_err(format!(
            "{context}.{key} must have length {N}"
        )));
    }
    let mut result = [0.0; N];
    for (index, slot) in result.iter_mut().enumerate() {
        let value = values.get_item(index)?;
        if !value.is_instance_of::<PyFloat>() {
            return Err(PyValueError::new_err(format!(
                "{context}.{key}[{index}] must be a binary64 Python float"
            )));
        }
        *slot = value.extract::<f64>()?;
        if !slot.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{context}.{key}[{index}] must be finite"
            )));
        }
        if *slot == 0.0 && slot.is_sign_negative() {
            return Err(PyValueError::new_err(format!(
                "{context}.{key}[{index}] uses noncanonical signed zero"
            )));
        }
    }
    Ok(result)
}

fn rotate_unit_quaternion(q: [f64; 4], vector: [f64; 3]) -> [f64; 3] {
    let [x, y, z, w] = q;
    let [vx, vy, vz] = vector;
    [
        (1.0 - 2.0 * (y * y + z * z)) * vx
            + 2.0 * (x * y - z * w) * vy
            + 2.0 * (x * z + y * w) * vz,
        2.0 * (x * y + z * w) * vx
            + (1.0 - 2.0 * (x * x + z * z)) * vy
            + 2.0 * (y * z - x * w) * vz,
        2.0 * (x * z - y * w) * vx
            + 2.0 * (y * z + x * w) * vy
            + (1.0 - 2.0 * (x * x + y * y)) * vz,
    ]
}

fn parse_native_transport_observation_planes(
    observation_planes: Option<&Bound<'_, PyList>>,
    event_capacity: usize,
) -> PyResult<(Vec<NativeTransportObservationPlane>, Vec<String>)> {
    let Some(observation_planes) = observation_planes else {
        if event_capacity != 0 {
            return Err(PyValueError::new_err(
                "native transport session event_capacity requires observation_planes",
            ));
        }
        return Ok((Vec::new(), Vec::new()));
    };
    if observation_planes.is_empty() {
        if event_capacity != 0 {
            return Err(PyValueError::new_err(
                "native transport session event_capacity must be zero when observation_planes is empty",
            ));
        }
        return Ok((Vec::new(), Vec::new()));
    }
    if event_capacity == 0 {
        return Err(PyValueError::new_err(
            "native transport session observation_planes require a positive event_capacity",
        ));
    }

    let mut parsed = Vec::with_capacity(observation_planes.len());
    let mut names = Vec::with_capacity(observation_planes.len());
    let mut unique_names = HashSet::with_capacity(observation_planes.len());
    for index in 0..observation_planes.len() {
        let context = format!("native transport session observation_planes[{index}]");
        let item = observation_planes.get_item(index)?;
        let plane = item
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a mapping")))?;
        require_exact_keys(
            plane,
            &[
                "name",
                "origin_m",
                "orientation_quaternion_xyzw",
                "half_extent_m",
            ],
            &context,
        )?;
        let name = extract_nonempty_string(plane, "name", &context)?;
        if !unique_names.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "native transport session observation_planes contains duplicate name `{name}`"
            )));
        }
        let origin_m = extract_f64_list::<3>(plane, "origin_m", &context)?;
        let orientation_quaternion_xyzw =
            extract_f64_list::<4>(plane, "orientation_quaternion_xyzw", &context)?;
        let quaternion_norm = orientation_quaternion_xyzw
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if (quaternion_norm - 1.0).abs() > 1.0e-12 {
            return Err(PyValueError::new_err(format!(
                "{context}.orientation_quaternion_xyzw must have unit norm"
            )));
        }
        let half_extent_m = extract_f64_list::<2>(plane, "half_extent_m", &context)?;
        if half_extent_m.iter().any(|value| *value <= 0.0) {
            return Err(PyValueError::new_err(format!(
                "{context}.half_extent_m values must be strictly positive"
            )));
        }
        parsed.push(NativeTransportObservationPlane {
            name: name.clone(),
            origin_m,
            normal: rotate_unit_quaternion(orientation_quaternion_xyzw, [0.0, 0.0, 1.0]),
            u_axis: rotate_unit_quaternion(orientation_quaternion_xyzw, [1.0, 0.0, 0.0]),
            v_axis: rotate_unit_quaternion(orientation_quaternion_xyzw, [0.0, 1.0, 0.0]),
            half_extent_m,
        });
        names.push(name);
    }
    Ok((parsed, names))
}

pub(crate) fn parse_native_transport_observation_planes_v2(
    observation_planes: Option<&Bound<'_, PyList>>,
    event_capacity: usize,
) -> PyResult<Vec<NativeTransportObservationPlane>> {
    match observation_planes {
        None => Ok(Vec::new()),
        Some(planes) if planes.is_empty() => Ok(Vec::new()),
        Some(planes) => parse_native_transport_observation_planes(Some(planes), event_capacity)
            .map(|(parsed, _)| parsed),
    }
}

pub(crate) fn parse_native_transport_apertures_v2(
    apertures: Option<&Bound<'_, PyList>>,
) -> PyResult<Vec<NativeTransportApertureV2>> {
    let Some(apertures) = apertures else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::with_capacity(apertures.len());
    let mut unique_names = HashSet::with_capacity(apertures.len());
    for index in 0..apertures.len() {
        let context = format!("native transport session v2 apertures[{index}]");
        let item = apertures.get_item(index)?;
        let aperture = item
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a mapping")))?;
        require_exact_keys(
            aperture,
            &[
                "name",
                "origin_m",
                "orientation_quaternion_xyzw",
                "shape",
                "opening_m",
                "policy",
            ],
            &context,
        )?;
        let name = extract_nonempty_string(aperture, "name", &context)?;
        if !unique_names.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "native transport session v2 apertures contains duplicate name `{name}`"
            )));
        }
        let origin_m = extract_f64_list::<3>(aperture, "origin_m", &context)?;
        let orientation_quaternion_xyzw =
            extract_f64_list::<4>(aperture, "orientation_quaternion_xyzw", &context)?;
        let quaternion_norm = orientation_quaternion_xyzw
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if (quaternion_norm - 1.0).abs() > 1.0e-12 {
            return Err(PyValueError::new_err(format!(
                "{context}.orientation_quaternion_xyzw must have unit norm"
            )));
        }
        let opening_m = extract_f64_list::<2>(aperture, "opening_m", &context)?;
        let shape = match extract_string(aperture, "shape", &context)?.as_str() {
            "circular" => {
                if opening_m[0] <= 0.0 || opening_m[0] != opening_m[1] {
                    return Err(PyValueError::new_err(format!(
                        "{context}.opening_m for circular shape must contain two identical positive radii"
                    )));
                }
                NativeTransportApertureShapeV2::Circular {
                    radius_m: opening_m[0],
                }
            }
            "rectangular" => {
                if opening_m.iter().any(|value| *value <= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "{context}.opening_m for rectangular shape must contain two positive half extents"
                    )));
                }
                NativeTransportApertureShapeV2::Rectangular {
                    half_extent_m: opening_m,
                }
            }
            "annular" => {
                if opening_m[0] < 0.0 || opening_m[0] >= opening_m[1] {
                    return Err(PyValueError::new_err(format!(
                        "{context}.opening_m for annular shape requires 0 <= inner radius < outer radius"
                    )));
                }
                NativeTransportApertureShapeV2::Annular {
                    inner_radius_m: opening_m[0],
                    outer_radius_m: opening_m[1],
                }
            }
            value => {
                return Err(PyValueError::new_err(format!(
                    "{context}.shape `{value}` is unsupported; expected circular, rectangular, or annular"
                )))
            }
        };
        let policy = match extract_string(aperture, "policy", &context)?.as_str() {
            "absorb" => NativeTransportAperturePolicyV2::Absorb,
            "record_and_absorb" => NativeTransportAperturePolicyV2::RecordAndAbsorb,
            value => {
                let message = format!(
                    "{context}.policy `{value}` is unsupported; expected absorb or record_and_absorb"
                );
                return Err(PyValueError::new_err(message));
            }
        };
        let descriptor = NativeTransportApertureV2 {
            name,
            origin_m,
            normal: rotate_unit_quaternion(orientation_quaternion_xyzw, [0.0, 0.0, 1.0]),
            u_axis: rotate_unit_quaternion(orientation_quaternion_xyzw, [1.0, 0.0, 0.0]),
            v_axis: rotate_unit_quaternion(orientation_quaternion_xyzw, [0.0, 1.0, 0.0]),
            shape,
            policy,
        };
        descriptor.validate().map_err(to_python_error)?;
        parsed.push(descriptor);
    }
    Ok(parsed)
}

pub(crate) fn parse_native_transport_tracking_domains_v2(
    tracking_domains: Option<&Bound<'_, PyList>>,
) -> PyResult<Vec<NativeTransportTrackingDomainV2>> {
    let Some(tracking_domains) = tracking_domains else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::with_capacity(tracking_domains.len());
    let mut unique_names = HashSet::with_capacity(tracking_domains.len());
    for index in 0..tracking_domains.len() {
        let context = format!("native transport session v2 tracking_domains[{index}]");
        let item = tracking_domains.get_item(index)?;
        let domain = item
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a mapping")))?;
        let domain_type = extract_string(domain, "type", &context)?;
        let (shape, expected_keys): (NativeTransportTrackingDomainShapeV2, &[&str]) =
            match domain_type.as_str() {
                "axis_aligned_box" => {
                    const KEYS: &[&str] = &[
                        "name",
                        "type",
                        "minimum_m",
                        "maximum_m",
                        "boundary_policy",
                    ];
                    require_exact_keys(domain, KEYS, &context)?;
                    (
                        NativeTransportTrackingDomainShapeV2::AxisAlignedBox {
                            minimum_m: extract_f64_list::<3>(domain, "minimum_m", &context)?,
                            maximum_m: extract_f64_list::<3>(domain, "maximum_m", &context)?,
                        },
                        KEYS,
                    )
                }
                "cylinder" => {
                    const KEYS: &[&str] = &[
                        "name",
                        "type",
                        "axis",
                        "axial_min_m",
                        "axial_max_m",
                        "radius_m",
                        "center_transverse_m",
                        "boundary_policy",
                    ];
                    require_exact_keys(domain, KEYS, &context)?;
                    let axis = match extract_string(domain, "axis", &context)?.as_str() {
                        "x" => NativeTransportTrackingDomainAxisV2::X,
                        "y" => NativeTransportTrackingDomainAxisV2::Y,
                        "z" => NativeTransportTrackingDomainAxisV2::Z,
                        value => {
                            return Err(PyValueError::new_err(format!(
                                "{context}.axis `{value}` is unsupported; expected x, y, or z"
                            )))
                        }
                    };
                    (
                        NativeTransportTrackingDomainShapeV2::Cylinder {
                            axis,
                            axial_min_m: extract_f64(domain, "axial_min_m", &context)?,
                            axial_max_m: extract_f64(domain, "axial_max_m", &context)?,
                            radius_m: extract_f64(domain, "radius_m", &context)?,
                            center_transverse_m: extract_f64_list::<2>(
                                domain,
                                "center_transverse_m",
                                &context,
                            )?,
                        },
                        KEYS,
                    )
                }
                value => {
                    return Err(PyValueError::new_err(format!(
                        "{context}.type `{value}` is unsupported; expected axis_aligned_box or cylinder"
                    )))
                }
            };
        debug_assert_eq!(domain.len(), expected_keys.len());
        let name = extract_nonempty_string(domain, "name", &context)?;
        if !unique_names.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "native transport session v2 tracking_domains contains duplicate name `{name}`"
            )));
        }
        let policy = match extract_string(domain, "boundary_policy", &context)?.as_str() {
            "terminate" => NativeTransportTrackingDomainPolicyV2::Terminate,
            "record_exit_and_remove" => {
                NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove
            }
            value => {
                return Err(PyValueError::new_err(format!(
                    "{context}.boundary_policy `{value}` is unsupported; expected terminate or record_exit_and_remove"
                )))
            }
        };
        let descriptor = NativeTransportTrackingDomainV2 {
            name,
            shape,
            policy,
        };
        descriptor.validate().map_err(to_python_error)?;
        parsed.push(descriptor);
    }
    Ok(parsed)
}

fn canonical_descriptor_sha256(py: Python<'_>, descriptor: &Bound<'_, PyDict>) -> PyResult<String> {
    let payload = descriptor.call_method0("copy")?;
    let payload = payload.downcast::<PyDict>()?;
    payload.del_item("payload_sha256")?;
    let json = py.import_bound("json")?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("allow_nan", false)?;
    kwargs.set_item("ensure_ascii", false)?;
    kwargs.set_item("separators", (",", ":"))?;
    kwargs.set_item("sort_keys", true)?;
    let canonical = json
        .getattr("dumps")?
        .call((payload,), Some(&kwargs))?
        .extract::<String>()?;
    let hashlib = py.import_bound("hashlib")?;
    hashlib
        .getattr("sha256")?
        .call1((canonical.as_bytes(),))?
        .call_method0("hexdigest")?
        .extract::<String>()
}

fn supported_v2_opcode(kind: &str) -> bool {
    matches!(
        kind,
        "uniform" | "glaser_round_lens" | "ideal_parallel_plate_gap" | "ideal_magnetic_multipole"
    )
}

fn derived_float_matches(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 32.0 * f64::EPSILON * expected.abs().max(1.0)
}

fn parse_static_field_program_v2(
    py: Python<'_>,
    descriptor: &Bound<'_, PyDict>,
) -> PyResult<ParsedStaticFieldProgramV2> {
    require_exact_keys(
        descriptor,
        STATIC_FIELD_PROGRAM_V2_ROOT_KEYS,
        "static field program v2 descriptor",
    )?;
    require_literal(
        descriptor,
        "descriptor_version",
        STATIC_FIELD_PROGRAM_V2_DESCRIPTOR_VERSION,
        "static field program v2 descriptor",
    )?;
    let abi_version = extract_u32(
        descriptor,
        "abi_version",
        "static field program v2 descriptor",
    )?;
    if abi_version != STATIC_FIELD_PROGRAM_V2_ABI_VERSION {
        return Err(PyValueError::new_err(format!(
            "unsupported static field program ABI version {abi_version}; expected {}",
            STATIC_FIELD_PROGRAM_V2_ABI_VERSION
        )));
    }
    for (key, expected) in [
        ("coordinate_convention", "right_handed_global_cartesian_xyz"),
        ("field_coordinate_frame", "global"),
        (
            "component_transform_field_effect",
            "none_fields_are_already_global",
        ),
        ("time_semantics", "static_prescribed_fields_only"),
        (
            "sampling_semantics",
            "all_opcodes_at_one_predicted_second_order_spatial_midpoint",
        ),
        (
            "superposition_semantics",
            "electric_and_magnetic_terms_left_folded_in_active_field_declaration_order",
        ),
        (
            "validity_semantics",
            "hard_error_at_initial_predicted_midpoint_and_returned_positions_for_every_bounded_opcode",
        ),
        (
            "gap_support_semantics",
            "closed_axial_gap_includes_both_faces_and_is_zero_outside",
        ),
        (
            "multipole_support_semantics",
            "validity_domain_is_not_finite_support_and_field_is_z_invariant_within_it",
        ),
        (
            "descriptor_numeric_semantics",
            "finite_binary64_si_source_and_kernel_derived_values",
        ),
        (
            "response_model_semantics",
            "response_models_not_supported_until_component_program_provenance_is_linked",
        ),
    ] {
        require_literal(
            descriptor,
            key,
            expected,
            "static field program v2 descriptor",
        )?;
    }

    let payload_sha256 = extract_string(
        descriptor,
        "payload_sha256",
        "static field program v2 descriptor",
    )?;
    if payload_sha256.len() != 64
        || !payload_sha256
            .bytes()
            .all(|value| value.is_ascii_digit() || (b'a'..=b'f').contains(&value))
    {
        return Err(PyValueError::new_err(
            "static field program v2 descriptor.payload_sha256 must be 64 lowercase hexadecimal characters",
        ));
    }
    let recomputed_sha256 = canonical_descriptor_sha256(py, descriptor)?;
    if payload_sha256 != recomputed_sha256 {
        return Err(PyValueError::new_err(format!(
            "static field program v2 payload SHA-256 mismatch: submitted {payload_sha256}, recomputed {recomputed_sha256}"
        )));
    }

    let source_field_order = required_item(
        descriptor,
        "source_field_order",
        "static field program v2 descriptor",
    )?;
    let source_field_order = source_field_order.downcast::<PyList>().map_err(|_| {
        PyValueError::new_err(
            "static field program v2 descriptor.source_field_order must be a JSON array",
        )
    })?;
    if source_field_order.is_empty() {
        return Err(PyValueError::new_err(
            "static field program v2 requires at least one source field",
        ));
    }
    let mut identities = Vec::with_capacity(source_field_order.len());
    let mut unique_names = HashSet::with_capacity(source_field_order.len());
    for (expected_index, identity) in source_field_order.iter().enumerate() {
        let context = format!("static field program v2 source_field_order[{expected_index}]");
        let identity = identity
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a JSON object")))?;
        require_exact_keys(identity, &["declaration_index", "name", "type"], &context)?;
        let declaration_index = extract_usize(identity, "declaration_index", &context)?;
        if declaration_index != expected_index {
            return Err(PyValueError::new_err(format!(
                "{context}.declaration_index must be contiguous and equal {expected_index}"
            )));
        }
        let name = extract_nonempty_string(identity, "name", &context)?;
        if !unique_names.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "static field program v2 source field name `{name}` is duplicated"
            )));
        }
        let kind = extract_string(identity, "type", &context)?;
        if !supported_v2_opcode(&kind) {
            return Err(PyValueError::new_err(format!(
                "unsupported static field program v2 opcode `{kind}`"
            )));
        }
        identities.push((declaration_index, name, kind));
    }

    let opcodes = required_item(descriptor, "opcodes", "static field program v2 descriptor")?;
    let opcodes = opcodes.downcast::<PyList>().map_err(|_| {
        PyValueError::new_err("static field program v2 descriptor.opcodes must be a JSON array")
    })?;
    if opcodes.len() != identities.len() {
        return Err(PyValueError::new_err(
            "static field program v2 opcodes must cover every source field exactly once",
        ));
    }

    let mut terms = Vec::with_capacity(opcodes.len());
    let mut opcode_order = Vec::with_capacity(opcodes.len());
    let mut uniform_count = 0;
    let mut glaser_count = 0;
    let mut gap_count = 0;
    let mut multipole_count = 0;
    for (expected_index, opcode) in opcodes.iter().enumerate() {
        let context = format!("static field program v2 opcodes[{expected_index}]");
        let opcode = opcode
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a JSON object")))?;
        let kind = extract_string(opcode, "type", &context)?;
        if !supported_v2_opcode(&kind) {
            return Err(PyValueError::new_err(format!(
                "unsupported static field program v2 opcode `{kind}` at index {expected_index}"
            )));
        }
        let expected_keys: &[&str] = match kind.as_str() {
            "uniform" => &[
                "declaration_index",
                "type",
                "name",
                "electric_v_per_m",
                "magnetic_t",
                "approximation",
                "provenance",
            ],
            "glaser_round_lens" => &[
                "declaration_index",
                "type",
                "name",
                "peak_magnetic_field_t",
                "center_m",
                "characteristic_length_m",
                "validity_radius_m",
                "validity_axial_domain_global_z_m",
                "outside_validity",
                "approximation",
                "provenance",
                "trajectory_assumption",
                "evaluation_dtype",
            ],
            "ideal_parallel_plate_gap" => &[
                "declaration_index",
                "type",
                "name",
                "axis",
                "axis_index",
                "center_m",
                "gap_length_m",
                "half_gap_length_m",
                "gap_voltage_v",
                "interior_electric_field_v_per_m",
                "validity_radius_m",
                "outside_validity",
                "approximation",
                "provenance",
                "field_coordinate_frame",
                "potential_reference",
                "voltage_semantics",
                "support_policy",
                "calibrated_geometry",
                "manufacturer_calibrated",
                "manufacturer_claim",
                "trajectory_assumption",
                "time_dependence",
                "evaluation_dtype",
            ],
            "ideal_magnetic_multipole" => &[
                "declaration_index",
                "type",
                "name",
                "order",
                "strength_si_t_per_m_power_order_minus_one",
                "strength_length_exponent",
                "center_m",
                "orientation_rad",
                "orientation_cos",
                "orientation_sin",
                "field_coordinate_frame",
                "validity_radius_m",
                "validity_axial_domain_relative_to_center_m",
                "outside_validity",
                "approximation",
                "convention",
                "provenance",
                "calibrated_geometry",
                "manufacturer_claim",
                "trajectory_assumption",
                "time_dependence",
                "evaluation_dtype",
            ],
            _ => unreachable!(),
        };
        require_exact_keys(opcode, expected_keys, &context)?;
        let declaration_index = extract_usize(opcode, "declaration_index", &context)?;
        let name = extract_nonempty_string(opcode, "name", &context)?;
        let identity = &identities[expected_index];
        if declaration_index != identity.0 || name != identity.1 || kind != identity.2 {
            return Err(PyValueError::new_err(format!(
                "{context} does not match source_field_order[{expected_index}]"
            )));
        }

        let term = match kind.as_str() {
            "uniform" => {
                require_literal(
                    opcode,
                    "approximation",
                    "exact_prescribed_uniform_field",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "provenance",
                    "user_configured_analytical_model",
                    &context,
                )?;
                uniform_count += 1;
                StaticFieldTermV2::Uniform(UniformFields {
                    electric_v_per_m: extract_f64_list(opcode, "electric_v_per_m", &context)?,
                    magnetic_t: extract_f64_list(opcode, "magnetic_t", &context)?,
                })
            }
            "glaser_round_lens" => {
                require_literal(opcode, "outside_validity", "error", &context)?;
                require_literal(
                    opcode,
                    "approximation",
                    "third_order_near_axis_source_free_expansion_of_glaser_axial_field",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "provenance",
                    "analytical_glaser_profile_user_parameters",
                    &context,
                )?;
                require_literal(opcode, "trajectory_assumption", "none", &context)?;
                require_literal(opcode, "evaluation_dtype", "float64", &context)?;
                glaser_count += 1;
                StaticFieldTermV2::Glaser(GlaserMagneticField {
                    peak_magnetic_t: extract_f64(opcode, "peak_magnetic_field_t", &context)?,
                    center_m: extract_f64_list(opcode, "center_m", &context)?,
                    characteristic_length_m: extract_f64(
                        opcode,
                        "characteristic_length_m",
                        &context,
                    )?,
                    validity_radius_m: extract_f64(opcode, "validity_radius_m", &context)?,
                    validity_z_m: extract_f64_list(
                        opcode,
                        "validity_axial_domain_global_z_m",
                        &context,
                    )?,
                })
            }
            "ideal_parallel_plate_gap" => {
                let axis_name = extract_string(opcode, "axis", &context)?;
                let axis = match axis_name.as_str() {
                    "x" => CartesianAxis::X,
                    "y" => CartesianAxis::Y,
                    "z" => CartesianAxis::Z,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "{context}.axis must be x, y, or z"
                        )))
                    }
                };
                let axis_index = extract_u32(opcode, "axis_index", &context)?;
                if axis_index != axis.index() as u32 {
                    return Err(PyValueError::new_err(format!(
                        "{context}.axis_index does not match axis"
                    )));
                }
                let gap_length_m = extract_f64(opcode, "gap_length_m", &context)?;
                let half_gap_length_m = extract_f64(opcode, "half_gap_length_m", &context)?;
                if half_gap_length_m != 0.5 * gap_length_m {
                    return Err(PyValueError::new_err(format!(
                        "{context}.half_gap_length_m is inconsistent"
                    )));
                }
                let gap_voltage_v = extract_f64(opcode, "gap_voltage_v", &context)?;
                let interior_electric =
                    extract_f64_list::<3>(opcode, "interior_electric_field_v_per_m", &context)?;
                let mut expected_electric = [0.0; 3];
                expected_electric[axis.index()] = -gap_voltage_v / gap_length_m;
                if interior_electric != expected_electric {
                    return Err(PyValueError::new_err(format!(
                        "{context}.interior_electric_field_v_per_m is inconsistent"
                    )));
                }
                require_literal(opcode, "outside_validity", "error", &context)?;
                require_literal(
                    opcode,
                    "approximation",
                    "infinite_parallel_plates_with_abrupt_hard_edges",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "provenance",
                    "user_parameterized_analytical_reference_field",
                    &context,
                )?;
                require_literal(opcode, "field_coordinate_frame", "global", &context)?;
                require_literal(
                    opcode,
                    "potential_reference",
                    "upstream_region_zero",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "voltage_semantics",
                    "downstream_minus_upstream_electrode_potential",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "support_policy",
                    "zero_outside_closed_gap_with_interior_field_on_faces",
                    &context,
                )?;
                extract_false(opcode, "calibrated_geometry", &context)?;
                extract_false(opcode, "manufacturer_calibrated", &context)?;
                extract_false(opcode, "manufacturer_claim", &context)?;
                require_literal(opcode, "trajectory_assumption", "none", &context)?;
                require_literal(opcode, "time_dependence", "static", &context)?;
                require_literal(opcode, "evaluation_dtype", "float64", &context)?;
                gap_count += 1;
                StaticFieldTermV2::ParallelPlateGap(ParallelPlateGapField {
                    axis,
                    center_m: extract_f64_list(opcode, "center_m", &context)?,
                    gap_length_m,
                    gap_voltage_v,
                    validity_radius_m: extract_f64(opcode, "validity_radius_m", &context)?,
                })
            }
            "ideal_magnetic_multipole" => {
                let order = extract_u32(opcode, "order", &context)?;
                if order == 0 {
                    return Err(PyValueError::new_err(format!(
                        "{context}.order must be at least one"
                    )));
                }
                let strength_length_exponent =
                    extract_u32(opcode, "strength_length_exponent", &context)?;
                if strength_length_exponent != order - 1 {
                    return Err(PyValueError::new_err(format!(
                        "{context}.strength_length_exponent must equal order - 1"
                    )));
                }
                let orientation_rad = extract_f64(opcode, "orientation_rad", &context)?;
                let orientation_cos = extract_f64(opcode, "orientation_cos", &context)?;
                let orientation_sin = extract_f64(opcode, "orientation_sin", &context)?;
                let (expected_sin, expected_cos) = orientation_rad.sin_cos();
                if !derived_float_matches(orientation_cos, expected_cos)
                    || !derived_float_matches(orientation_sin, expected_sin)
                {
                    return Err(PyValueError::new_err(format!(
                        "{context} orientation cosine/sine are inconsistent with orientation_rad"
                    )));
                }
                require_literal(opcode, "field_coordinate_frame", "global", &context)?;
                require_literal(opcode, "outside_validity", "error", &context)?;
                require_literal(
                    opcode,
                    "approximation",
                    "ideal_z_invariant_current_free_2d_magnetic_multipole",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "convention",
                    "B_y_plus_i_B_x_equals_G_n_times_x_plus_i_y_power_n_minus_1",
                    &context,
                )?;
                require_literal(
                    opcode,
                    "provenance",
                    "user_configured_analytical_model",
                    &context,
                )?;
                extract_false(opcode, "calibrated_geometry", &context)?;
                extract_false(opcode, "manufacturer_claim", &context)?;
                require_literal(opcode, "trajectory_assumption", "none", &context)?;
                require_literal(opcode, "time_dependence", "static", &context)?;
                require_literal(opcode, "evaluation_dtype", "float64", &context)?;
                multipole_count += 1;
                StaticFieldTermV2::MagneticMultipole(MagneticMultipoleField {
                    order,
                    strength_si: extract_f64(
                        opcode,
                        "strength_si_t_per_m_power_order_minus_one",
                        &context,
                    )?,
                    center_m: extract_f64_list(opcode, "center_m", &context)?,
                    orientation_cos,
                    orientation_sin,
                    validity_radius_m: extract_f64(opcode, "validity_radius_m", &context)?,
                    validity_z_m: extract_f64_list(
                        opcode,
                        "validity_axial_domain_relative_to_center_m",
                        &context,
                    )?,
                })
            }
            _ => unreachable!(),
        };
        opcode_order.push(kind);
        terms.push(term);
    }
    let program = StaticFieldProgramV2::new(terms);
    program.validate().map_err(to_python_error)?;
    Ok(ParsedStaticFieldProgramV2 {
        program,
        descriptor_version: STATIC_FIELD_PROGRAM_V2_DESCRIPTOR_VERSION.to_owned(),
        payload_sha256,
        opcode_order,
        source_field_names: identities.into_iter().map(|identity| identity.1).collect(),
        uniform_count,
        glaser_count,
        gap_count,
        multipole_count,
    })
}

fn valid_lower_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn extract_json_vec3_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<[f64; 3]>> {
    let rows = value.downcast::<PyList>().map_err(|_| {
        PyValueError::new_err(format!(
            "{context} must be a JSON array of three-value rows"
        ))
    })?;
    rows.iter()
        .enumerate()
        .map(|(index, row)| {
            let values = row.extract::<Vec<f64>>().map_err(|_| {
                PyValueError::new_err(format!(
                    "{context}[{index}] must be a JSON array of three finite numbers"
                ))
            })?;
            <[f64; 3]>::try_from(values).map_err(|values| {
                PyValueError::new_err(format!(
                    "{context}[{index}] has {} values; expected exactly three",
                    values.len()
                ))
            })
        })
        .collect()
}

pub(crate) fn parse_static_field_program_v3(
    py: Python<'_>,
    descriptor: &Bound<'_, PyDict>,
) -> PyResult<ParsedStaticFieldProgramV3> {
    parse_static_field_program_v3_with_digest_policy(py, descriptor, true)
}

fn parse_static_field_program_v3_with_digest_policy(
    py: Python<'_>,
    descriptor: &Bound<'_, PyDict>,
    verify_submitted_digests: bool,
) -> PyResult<ParsedStaticFieldProgramV3> {
    const ROOT_KEYS: &[&str] = &[
        "descriptor_version",
        "abi_version",
        "analytical_program_v2",
        "terms",
        "source_content_sha256",
    ];
    require_exact_keys(descriptor, ROOT_KEYS, "static field program v3 descriptor")?;
    require_literal(
        descriptor,
        "descriptor_version",
        STATIC_FIELD_PROGRAM_V3_DESCRIPTOR_VERSION,
        "static field program v3 descriptor",
    )?;
    let abi_version = extract_u32(
        descriptor,
        "abi_version",
        "static field program v3 descriptor",
    )?;
    if abi_version != STATIC_FIELD_PROGRAM_V3_ABI_VERSION {
        return Err(PyValueError::new_err(format!(
            "unsupported static field program ABI version {abi_version}; expected {}",
            STATIC_FIELD_PROGRAM_V3_ABI_VERSION
        )));
    }

    let analytical_value = required_item(
        descriptor,
        "analytical_program_v2",
        "static field program v3 descriptor",
    )?;
    let analytical = if analytical_value.is_none() {
        None
    } else {
        let dict = analytical_value.downcast::<PyDict>().map_err(|_| {
            PyValueError::new_err(
                "static field program v3 descriptor.analytical_program_v2 must be a v2 descriptor or None",
            )
        })?;
        Some(parse_static_field_program_v2(py, dict)?)
    };
    let analytical_terms = analytical
        .as_ref()
        .map(|parsed| parsed.program.terms.as_slice())
        .unwrap_or(&[]);
    let analytical_names = analytical
        .as_ref()
        .map(|parsed| parsed.source_field_names.as_slice())
        .unwrap_or(&[]);

    let terms_value = required_item(descriptor, "terms", "static field program v3 descriptor")?;
    let terms_value = terms_value.downcast::<PyList>().map_err(|_| {
        PyValueError::new_err("static field program v3 descriptor.terms must be a JSON array")
    })?;
    if terms_value.is_empty() {
        return Err(PyValueError::new_err(
            "static field program v3 requires at least one term",
        ));
    }
    let mut terms = Vec::with_capacity(terms_value.len());
    let mut opcode_order = Vec::with_capacity(terms_value.len());
    let mut source_field_names = Vec::with_capacity(terms_value.len());
    let mut map_source_sha256 = Vec::new();
    let mut used_analytical = HashSet::with_capacity(analytical_terms.len());
    let mut used_names = HashSet::with_capacity(terms_value.len());

    for (index, term_value) in terms_value.iter().enumerate() {
        let context = format!("static field program v3 terms[{index}]");
        let term = term_value
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("{context} must be a JSON object")))?;
        let kind = extract_string(term, "type", &context)?;
        match kind.as_str() {
            "analytical" => {
                require_exact_keys(term, &["type", "analytical_index"], &context)?;
                let analytical_index = extract_usize(term, "analytical_index", &context)?;
                let analytical_term = analytical_terms.get(analytical_index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{context}.analytical_index {analytical_index} is out of range"
                    ))
                })?;
                if !used_analytical.insert(analytical_index) {
                    return Err(PyValueError::new_err(format!(
                        "{context}.analytical_index {analytical_index} is duplicated"
                    )));
                }
                let name = analytical_names[analytical_index].clone();
                if !used_names.insert(name.clone()) {
                    return Err(PyValueError::new_err(format!(
                        "static field program v3 source field name `{name}` is duplicated"
                    )));
                }
                opcode_order.push(analytical_term.kind().to_owned());
                source_field_names.push(name);
                terms.push(StaticFieldTermV3::Analytical(analytical_term.clone()));
            }
            "rectilinear_map" => {
                require_exact_keys(
                    term,
                    &[
                        "type",
                        "name",
                        "x_m",
                        "y_m",
                        "z_m",
                        "electric_v_per_m",
                        "magnetic_t",
                        "out_of_bounds",
                        "source_content_sha256",
                    ],
                    &context,
                )?;
                let name = extract_nonempty_string(term, "name", &context)?;
                if !used_names.insert(name.clone()) {
                    return Err(PyValueError::new_err(format!(
                        "static field program v3 source field name `{name}` is duplicated"
                    )));
                }
                let x_m = required_item(term, "x_m", &context)?.extract::<Vec<f64>>()?;
                let y_m = required_item(term, "y_m", &context)?.extract::<Vec<f64>>()?;
                let z_m = required_item(term, "z_m", &context)?.extract::<Vec<f64>>()?;
                let electric_v_per_m = extract_json_vec3_rows(
                    &required_item(term, "electric_v_per_m", &context)?,
                    &format!("{context}.electric_v_per_m"),
                )?;
                let magnetic_t = extract_json_vec3_rows(
                    &required_item(term, "magnetic_t", &context)?,
                    &format!("{context}.magnetic_t"),
                )?;
                let out_of_bounds = extract_string(term, "out_of_bounds", &context)?
                    .parse::<MapOutOfBoundsPolicy>()
                    .map_err(to_python_error)?;
                let map = RectilinearFieldMap {
                    x_m,
                    y_m,
                    z_m,
                    electric_v_per_m,
                    magnetic_t,
                    out_of_bounds,
                };
                map.validate().map_err(to_python_error)?;
                let recomputed_digest =
                    rectilinear_map_source_sha256(&map).map_err(to_python_error)?;
                if verify_submitted_digests {
                    let submitted_digest = extract_string(term, "source_content_sha256", &context)?;
                    if !valid_lower_sha256(&submitted_digest) {
                        return Err(PyValueError::new_err(format!(
                            "{context}.source_content_sha256 must be 64 lowercase hexadecimal characters"
                        )));
                    }
                    if submitted_digest != recomputed_digest {
                        return Err(PyValueError::new_err(format!(
                            "{context} source SHA-256 mismatch: submitted {submitted_digest}, recomputed {recomputed_digest}"
                        )));
                    }
                }
                opcode_order.push("rectilinear_map".to_owned());
                source_field_names.push(name);
                map_source_sha256.push(recomputed_digest);
                terms.push(StaticFieldTermV3::RectilinearMap(map));
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported static field program v3 term type `{kind}` at index {index}"
                )))
            }
        }
    }
    if used_analytical.len() != analytical_terms.len() {
        return Err(PyValueError::new_err(
            "static field program v3 analytical terms must reference every supplied v2 opcode exactly once",
        ));
    }
    let program = StaticFieldProgramV3::new(terms);
    program.validate().map_err(to_python_error)?;
    let recomputed_program_digest = program.source_content_sha256().map_err(to_python_error)?;
    let source_content_sha256 = if verify_submitted_digests {
        let submitted = extract_string(
            descriptor,
            "source_content_sha256",
            "static field program v3 descriptor",
        )?;
        if !valid_lower_sha256(&submitted) {
            return Err(PyValueError::new_err(
                "static field program v3 descriptor.source_content_sha256 must be 64 lowercase hexadecimal characters",
            ));
        }
        if submitted != recomputed_program_digest {
            return Err(PyValueError::new_err(format!(
                "static field program v3 source SHA-256 mismatch: submitted {submitted}, recomputed {recomputed_program_digest}"
            )));
        }
        submitted
    } else {
        recomputed_program_digest
    };
    let analytical_counts = analytical
        .as_ref()
        .map(|parsed| {
            [
                parsed.uniform_count,
                parsed.glaser_count,
                parsed.gap_count,
                parsed.multipole_count,
            ]
        })
        .unwrap_or([0; 4]);
    Ok(ParsedStaticFieldProgramV3 {
        program,
        descriptor_version: STATIC_FIELD_PROGRAM_V3_DESCRIPTOR_VERSION.to_owned(),
        source_content_sha256,
        opcode_order,
        source_field_names,
        typed_counts: [
            analytical_counts[0],
            analytical_counts[1],
            analytical_counts[2],
            analytical_counts[3],
            map_source_sha256.len(),
        ],
        map_source_sha256,
    })
}

/// Deep-copy a v3 draft and fill every source-content digest. Draft digest
/// values may be `None`; all other keys and typed values are validated first.
#[pyfunction]
fn attest_static_field_program_v3(
    py: Python<'_>,
    program: &Bound<'_, PyDict>,
) -> PyResult<PyObject> {
    let parsed = parse_static_field_program_v3_with_digest_policy(py, program, false)?;
    let copy_module = py.import_bound("copy")?;
    let attested = copy_module.getattr("deepcopy")?.call1((program,))?;
    let attested = attested.downcast::<PyDict>()?;
    let terms = required_item(attested, "terms", "static field program v3 descriptor")?;
    let terms = terms.downcast::<PyList>()?;
    let mut map_index = 0_usize;
    for term in terms.iter() {
        let term = term.downcast::<PyDict>()?;
        if extract_string(term, "type", "static field program v3 term")? != "rectilinear_map" {
            continue;
        }
        let digest = parsed.map_source_sha256.get(map_index).ok_or_else(|| {
            PyRuntimeError::new_err(
                "static field program v3 attestation map count changed during deep copy",
            )
        })?;
        term.set_item("source_content_sha256", digest)?;
        map_index += 1;
    }
    if map_index != parsed.map_source_sha256.len() {
        return Err(PyRuntimeError::new_err(
            "static field program v3 attestation did not cover every parsed map",
        ));
    }
    attested.set_item("source_content_sha256", parsed.source_content_sha256)?;
    Ok(attested.clone().into_py(py))
}

#[pyfunction]
fn backend_report(py: Python<'_>) -> PyResult<PyObject> {
    let report = PyDict::new_bound(py);
    report.set_item("module", "tembeam_core")?;
    report.set_item("version", env!("CARGO_PKG_VERSION"))?;
    report.set_item("api_schema_version", 1)?;
    report.set_item("callable", "run_uniform_fields")?;
    report.set_item(
        "callables",
        [
            "run_uniform_fields",
            "run_glaser_fields",
            "run_rectilinear_map_fields",
            "run_static_field_program_v1",
            "run_static_field_program_v2",
            "prepare_static_field_program_v2",
            "run_prepared_static_field_program_v2",
            "release_prepared_static_field_program_v2",
            "create_native_transport_session_v1",
            "advance_native_transport_session_v1",
            "native_transport_session_v1_info",
            "close_native_transport_session_v1",
            "create_native_transport_session_v2",
            "advance_native_transport_session_v2",
            "native_transport_session_v2_info",
            "close_native_transport_session_v2",
            "attest_static_field_program_v3",
            "create_native_transport_session_v3",
            "advance_native_transport_session_v3",
            "native_transport_session_v3_info",
            "close_native_transport_session_v3",
            "create_time_dependent_transport_session_v1",
        ],
    )?;
    report.set_item("available_integrators", ["boris", "higuera_cary"])?;
    report.set_item(
        "available_field_models",
        [
            "uniform_static",
            "glaser_round_lens_third_order",
            "rectilinear_field_map_trilinear",
            "static_field_program_v1",
            "static_field_program_v2",
            "static_field_program_v3",
        ],
    )?;
    report.set_item(
        "static_field_program_abi_versions",
        [
            STATIC_FIELD_PROGRAM_ABI_VERSION,
            STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
        ],
    )?;
    report.set_item("cuda_compiled", cfg!(feature = "cuda"))?;

    let cuda_devices = PyList::empty_bound(py);
    #[cfg(feature = "cuda")]
    let (available_backends, cuda_probe_error) = {
        let mut available_backends = vec!["cpu"];
        let mut cuda_probe_error = None;
        match cuda_device_count() {
            Ok(count) => {
                if count > 0 {
                    available_backends.push("cuda");
                }
                for index in 0..count {
                    match crate::cuda::device_info(index) {
                        Ok(device) => {
                            let entry = PyDict::new_bound(py);
                            entry.set_item("index", device.index)?;
                            entry.set_item("name", device.name)?;
                            entry.set_item(
                                "compute_capability",
                                format!("{}.{}", device.compute_major, device.compute_minor),
                            )?;
                            entry.set_item(
                                "total_global_memory_bytes",
                                device.total_global_memory_bytes,
                            )?;
                            entry.set_item("precision", "float64")?;
                            entry.set_item(
                                "precisions",
                                ["float64", "float32", "mixed_float32_fields"],
                            )?;
                            cuda_devices.append(entry)?;
                        }
                        Err(error) => {
                            cuda_probe_error = Some(error.to_string());
                            break;
                        }
                    }
                }
            }
            Err(error) => cuda_probe_error = Some(error.to_string()),
        }
        (available_backends, cuda_probe_error)
    };
    #[cfg(not(feature = "cuda"))]
    let (available_backends, cuda_probe_error) = (
        vec!["cpu"],
        Some("CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned()),
    );

    let cuda_available = available_backends.contains(&"cuda");
    report.set_item("available_backends", available_backends)?;
    let precision_by_backend = PyDict::new_bound(py);
    precision_by_backend.set_item("cpu", vec!["float64", "float32", "mixed_float32_fields"])?;
    if cuda_available {
        precision_by_backend
            .set_item("cuda", vec!["float64", "float32", "mixed_float32_fields"])?;
    }
    report.set_item("precision_by_backend", precision_by_backend)?;
    report.set_item("cuda_devices", cuda_devices)?;
    report.set_item("cuda_probe_error", cuda_probe_error)?;
    report.set_item(
        "backend_policy",
        "explicit gpu/cuda requests fail if unavailable; auto selection is recorded in result metadata",
    )?;
    let capabilities = PyDict::new_bound(py);
    let uniform = PyDict::new_bound(py);
    uniform.set_item("callable", "run_uniform_fields")?;
    uniform.set_item(
        "geometry",
        "spatially uniform static 3D electric and magnetic fields",
    )?;
    uniform.set_item("field_evaluation", "constant over every step")?;
    uniform.set_item("precision", "float64")?;
    uniform.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    uniform.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    capabilities.set_item("uniform_static", uniform)?;
    let glaser = PyDict::new_bound(py);
    glaser.set_item("callable", "run_glaser_fields")?;
    glaser.set_item(
        "geometry",
        "static rotationally symmetric Glaser axial field with source-free third-order near-axis Maxwell expansion",
    )?;
    glaser.set_item(
        "retained_terms",
        "B_r = -r B0'/2 + r^3 B0'''/16; B_z = B0 - r^2 B0''/4",
    )?;
    glaser.set_item(
        "field_evaluation",
        "predicted spatial midpoint of every step",
    )?;
    glaser.set_item(
        "validity_policy",
        "hard radial cylinder and global-z interval; no extrapolation on CPU or CUDA",
    )?;
    glaser.set_item("precision", "float64")?;
    glaser.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    glaser.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    capabilities.set_item("glaser_round_lens_third_order", glaser)?;
    let rectilinear = PyDict::new_bound(py);
    rectilinear.set_item("callable", "run_rectilinear_map_fields")?;
    rectilinear.set_item("geometry", "static rectilinear SI electric/magnetic grids")?;
    rectilinear.set_item("interpolation", "componentwise_trilinear")?;
    rectilinear.set_item("map_layout", "c_order_xyz_components")?;
    rectilinear.set_item("out_of_bounds", ["error", "zero", "clamp"])?;
    rectilinear.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    rectilinear.set_item(
        "mixed_storage_contract",
        "float32 axes/payload/gather/interpolation; float64 original bounds/state/pusher/diagnostics",
    )?;
    let map_storage_precision = PyDict::new_bound(py);
    map_storage_precision.set_item("float64", "float64")?;
    map_storage_precision.set_item("float32", "float32")?;
    map_storage_precision.set_item("mixed_float32_fields", "float32")?;
    rectilinear.set_item("map_storage_precision_by_precision", map_storage_precision)?;
    rectilinear.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    capabilities.set_item("rectilinear_field_map_trilinear", rectilinear)?;
    let static_program = PyDict::new_bound(py);
    static_program.set_item("callable", "run_static_field_program_v1")?;
    static_program.set_item("abi_version", STATIC_FIELD_PROGRAM_ABI_VERSION)?;
    static_program.set_item(
        "geometry",
        "fused static SI uniform E/B aggregate plus one or more ordered Glaser magnetic terms",
    )?;
    static_program.set_item(
        "glaser_tuple_layout",
        "(peak_magnetic_field_T, center_m_xyz, characteristic_length_m, validity_radius_m, validity_axial_domain_m)",
    )?;
    static_program.set_item("minimum_glaser_field_count", 1)?;
    static_program.set_item(
        "opcode_order",
        "uniform aggregate first, then Glaser terms in exact submitted order",
    )?;
    static_program.set_item(
        "superposition",
        "deterministic componentwise summation without opcode reordering",
    )?;
    static_program.set_item(
        "field_evaluation",
        "predicted spatial midpoint of every full or remainder step",
    )?;
    static_program.set_item(
        "validity_policy",
        "every initial, predicted-midpoint, and returned position must be inside every Glaser hard validity domain",
    )?;
    static_program.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    static_program.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    capabilities.set_item("static_field_program_v1", static_program)?;
    let static_program_v2 = PyDict::new_bound(py);
    static_program_v2.set_item("callable", "run_static_field_program_v2")?;
    static_program_v2.set_item("abi_version", STATIC_FIELD_PROGRAM_V2_ABI_VERSION)?;
    static_program_v2.set_item(
        "descriptor_version",
        STATIC_FIELD_PROGRAM_V2_DESCRIPTOR_VERSION,
    )?;
    static_program_v2.set_item(
        "accepted_program_argument",
        "canonical digest-attested Python descriptor dictionary",
    )?;
    static_program_v2.set_item(
        "opcode_types",
        [
            "uniform",
            "glaser_round_lens",
            "ideal_parallel_plate_gap",
            "ideal_magnetic_multipole",
        ],
    )?;
    static_program_v2.set_item(
        "opcode_order",
        "exact active-field declaration order without aggregation or reordering",
    )?;
    static_program_v2.set_item(
        "superposition",
        "deterministic componentwise left fold over ordered electric and magnetic terms",
    )?;
    static_program_v2.set_item(
        "field_evaluation",
        "one predicted spatial midpoint for every full or remainder step",
    )?;
    static_program_v2.set_item(
        "validity_policy",
        "every initial, predicted-midpoint, and returned position must be inside every bounded opcode hard validity domain",
    )?;
    static_program_v2.set_item(
        "descriptor_digest_validation",
        "SHA-256 recomputed over canonical Python JSON before typed opcode parsing",
    )?;
    static_program_v2.set_item("integrators", ["boris", "higuera_cary"])?;
    static_program_v2.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    static_program_v2.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    static_program_v2.set_item("raw_batch_call", true)?;
    static_program_v2.set_item("within_call_program_and_state_residency", true)?;
    static_program_v2.set_item("cross_call_program_residency", false)?;
    static_program_v2.set_item("cross_call_particle_state_residency", false)?;
    let prepared_execution = PyDict::new_bound(py);
    prepared_execution.set_item(
        "contract_version",
        PREPARED_STATIC_FIELD_PROGRAM_V2_CONTRACT_VERSION,
    )?;
    prepared_execution.set_item("prepare_callable", "prepare_static_field_program_v2")?;
    prepared_execution.set_item("run_callable", "run_prepared_static_field_program_v2")?;
    prepared_execution.set_item(
        "release_callable",
        "release_prepared_static_field_program_v2",
    )?;
    prepared_execution.set_item("immutable_program", true)?;
    prepared_execution.set_item("particle_call_semantics", "stateless")?;
    prepared_execution.set_item("cross_call_program_residency", true)?;
    let workspace_residency = PyDict::new_bound(py);
    workspace_residency.set_item("cpu", false)?;
    workspace_residency.set_item("cuda", cfg!(feature = "cuda"))?;
    prepared_execution.set_item(
        "cross_call_state_workspace_residency_by_backend",
        workspace_residency,
    )?;
    prepared_execution.set_item("cross_call_particle_state_residency", false)?;
    prepared_execution.set_item("native_event_orchestration", false)?;
    prepared_execution.set_item(
        "bound_configuration",
        [
            "descriptor_version",
            "payload_sha256",
            "backend",
            "precision",
            "device_index",
            "integrator",
        ],
    )?;
    prepared_execution.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    prepared_execution.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    prepared_execution.set_item("integrators", ["boris", "higuera_cary"])?;
    static_program_v2.set_item("prepared_execution", prepared_execution)?;
    let resident_session = PyDict::new_bound(py);
    resident_session.set_item("contract_version", NATIVE_TRANSPORT_SESSION_VERSION)?;
    resident_session.set_item("create_callable", "create_native_transport_session_v1")?;
    resident_session.set_item("advance_callable", "advance_native_transport_session_v1")?;
    resident_session.set_item("info_callable", "native_transport_session_v1_info")?;
    resident_session.set_item("close_callable", "close_native_transport_session_v1")?;
    resident_session.set_item("particle_call_semantics", "resident_until_terminal")?;
    resident_session.set_item("cross_call_particle_state_residency", true)?;
    resident_session.set_item("native_event_orchestration", true)?;
    resident_session.set_item("event_kinds", ["observation_plane_hit", "time_limit"])?;
    let observation_planes = PyDict::new_bound(py);
    observation_planes.set_item("argument", "observation_planes")?;
    observation_planes.set_item("event_capacity_argument", "event_capacity")?;
    observation_planes.set_item(
        "event_capacity_scope",
        "all_cumulative_events_including_initial_ownership_and_terminal_time_limits",
    )?;
    observation_planes.set_item("maximum_plane_count", "bounded_by_input_list")?;
    observation_planes.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    observation_planes.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    observation_planes.set_item(
        "geometry",
        "finite_closed_local_xy_rectangle_on_local_z_zero",
    )?;
    observation_planes.set_item(
        "orientation",
        "unit_quaternion_xyzw_active_local_to_global_right_handed_axes",
    )?;
    observation_planes.set_item("initial_state_ownership", true)?;
    observation_planes.set_item(
        "crossing_detection",
        "fixed_step_endpoint_strict_sign_bracket_with_start_on_plane_suppressed",
    )?;
    observation_planes.set_item("localization", "fixed_step_chord")?;
    observation_planes.set_item(
        "localization_limitation",
        "a crossing is inferred from accepted fixed-step endpoints; grazing and same-side recrossings can be missed",
    )?;
    observation_planes.set_item("event_delivery", "cumulative_events_plus_new_events_delta")?;
    observation_planes.set_item(
        "tie_order",
        "observation_plane_hit_before_time_limit_then_particle_index",
    )?;
    observation_planes.set_item("passive", true)?;
    resident_session.set_item("passive_observation_planes", observation_planes)?;
    resident_session.set_item("fixed_step_only", true)?;
    resident_session.set_item("static_field_program_v2_only", true)?;
    resident_session.set_item("terminal_state_download_only", true)?;
    resident_session.set_item("gpu_default_precision", "float32")?;
    resident_session.set_item("cpu_default_precision", "float64")?;
    resident_session.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    resident_session.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    resident_session.set_item("integrators", ["boris", "higuera_cary"])?;
    resident_session.set_item(
        "nonclaims",
        [
            "no_aperture_events",
            "no_adaptive_stepping",
            "no_trajectory_retention",
            "no_multi_gpu_scheduling",
            "no_checkpoint_or_restart",
        ],
    )?;
    static_program_v2.set_item("resident_transport_session", resident_session)?;
    let resident_session_v2 = PyDict::new_bound(py);
    resident_session_v2.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V2_VERSION)?;
    resident_session_v2.set_item("create_callable", "create_native_transport_session_v2")?;
    resident_session_v2.set_item("advance_callable", "advance_native_transport_session_v2")?;
    resident_session_v2.set_item("info_callable", "native_transport_session_v2_info")?;
    resident_session_v2.set_item("close_callable", "close_native_transport_session_v2")?;
    resident_session_v2.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    resident_session_v2.set_item("cuda_implemented", cfg!(feature = "cuda"))?;
    resident_session_v2.set_item("cuda_available", cuda_available)?;
    resident_session_v2.set_item("cuda_scope", "tagged_combined_geometry")?;
    resident_session_v2.set_item("cuda_requires_aperture", false)?;
    resident_session_v2.set_item("cuda_combined_observation_planes", cfg!(feature = "cuda"))?;
    resident_session_v2.set_item("cuda_tracking_domains", cfg!(feature = "cuda"))?;
    resident_session_v2.set_item("backend_fallback", false)?;
    resident_session_v2.set_item("precision_fallback", false)?;
    resident_session_v2.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    resident_session_v2.set_item("integrators", ["boris", "higuera_cary"])?;
    resident_session_v2.set_item("fixed_step_only", true)?;
    resident_session_v2.set_item("static_field_program_v2_only", true)?;
    resident_session_v2.set_item("particle_indices_preserved", true)?;
    resident_session_v2.set_item(
        "particle_statuses",
        ["active", "aperture_absorbed", "domain_exit", "time_limit"],
    )?;
    resident_session_v2.set_item(
        "event_kinds",
        [
            "observation_plane_hit",
            "aperture_intersection",
            "domain_exit",
            "time_limit",
        ],
    )?;
    resident_session_v2.set_item("aperture_shapes", ["circular", "rectangular", "annular"])?;
    resident_session_v2.set_item("aperture_policies", ["absorb", "record_and_absorb"])?;
    resident_session_v2.set_item(
        "tracking_domain_backends",
        if cfg!(feature = "cuda") {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    resident_session_v2.set_item("tracking_domain_shapes", ["axis_aligned_box", "cylinder"])?;
    resident_session_v2.set_item(
        "tracking_domain_policies",
        ["terminate", "record_exit_and_remove"],
    )?;
    resident_session_v2.set_item("tracking_domain_boundaries", "closed")?;
    resident_session_v2.set_item("tracking_domain_composition", "intersection_all_closed")?;
    resident_session_v2.set_item("opening_boundaries", "closed_transmitted")?;
    resident_session_v2.set_item("initial_state_ownership", true)?;
    resident_session_v2.set_item(
        "crossing_detection",
        "fixed_step_endpoint_strict_sign_bracket_with_start_on_plane_suppressed",
    )?;
    resident_session_v2.set_item(
        "localization_contract",
        NATIVE_TRANSPORT_SESSION_V2_LOCALIZATION_CONTRACT,
    )?;
    resident_session_v2.set_item(
        "localization_limitation",
        "accepted endpoint chords can miss grazing and same-side recrossings; blocked state uses chord interpolation without fractional pusher replay",
    )?;
    resident_session_v2.set_item(
        "event_capacity_scope",
        "one positive total bound over initial ownership, crossings, and terminal time-limit events",
    )?;
    resident_session_v2.set_item("event_delivery", "cumulative_events_plus_new_events_delta")?;
    resident_session_v2.set_item(
        "python_result_container_reuse",
        "exact_shared_state_and_full_history_delta_aliases",
    )?;
    resident_session_v2.set_item("python_new_events_alias_when_full_history", true)?;
    resident_session_v2.set_item(
        "cuda_event_transfer",
        if cfg!(feature = "cuda") {
            "incremental_device_queue_tail"
        } else {
            "unavailable_not_compiled"
        },
    )?;
    resident_session_v2.set_item(
        "cuda_status_transfer",
        if cfg!(feature = "cuda") {
            "event_derived_deltas_terminal_snapshot"
        } else {
            "unavailable_not_compiled"
        },
    )?;
    resident_session_v2.set_item(
        "tie_order",
        "time_then_causal_epoch_then_observation_then_transmitted_aperture_then_blocked_aperture_then_domain_exit_then_time_limit_then_particle_index_then_canonical_component_name",
    )?;
    let causal_epoch_order = PyDict::new_bound(py);
    causal_epoch_order.set_item("initial_state_ownership", 0)?;
    causal_epoch_order.set_item("accepted_step_chord", "step_index_plus_one")?;
    causal_epoch_order.set_item("fixed_time_limit", "completed_steps")?;
    resident_session_v2.set_item("causal_epoch_order", causal_epoch_order)?;
    let tracking_domain_localization = PyDict::new_bound(py);
    tracking_domain_localization.set_item("membership", "closed")?;
    tracking_domain_localization.set_item(
        "accepted_chord_eligibility",
        "closed_inside_start_to_exterior_endpoint",
    )?;
    tracking_domain_localization.set_item(
        "method",
        "analytic_aabb_slab_or_finite_cylinder_cap_and_radial_chord",
    )?;
    tracking_domain_localization.set_item("boundary_departure_step_fraction", 0.0)?;
    tracking_domain_localization.set_item(
        "limitation",
        "accepted endpoint chords can miss same-side curved-path exit and re-entry",
    )?;
    resident_session_v2.set_item("tracking_domain_localization", tracking_domain_localization)?;
    resident_session_v2.set_item("blocked_state_freeze", true)?;
    resident_session_v2.set_item("early_completion_when_all_absorbed", true)?;
    resident_session_v2.set_item("early_completion_when_all_terminal", true)?;
    resident_session_v2.set_item("pure_magnetic_conservation_diagnostic", true)?;
    resident_session_v2.set_item("conservation_granularity", "per_particle_maximum")?;
    resident_session_v2.set_item("conservation_sampling", "every_committed_accepted_state")?;
    resident_session_v2.set_item("conservation_exposure", "terminal_only")?;
    resident_session_v2.set_item("cuda_conservation_residency", "device_until_terminal")?;
    resident_session_v2.set_item(
        "nonclaims",
        [
            "no_finite_thickness_apertures",
            "no_scattering_or_diffraction",
            "no_adaptive_stepping",
            "no_unconditional_continuous_collision_detection",
            "no_trajectory_retention",
            "no_multi_gpu_scheduling",
            "no_checkpoint_or_restart",
        ],
    )?;
    static_program_v2.set_item("resident_transport_session_v2", resident_session_v2)?;
    static_program_v2.set_item(
        "nonclaims",
        [
            "raw_batch_has_no_cross_call_program_handle_or_cache",
            "raw_and_prepared_v1_have_no_cross_call_particle_state_residency",
            "raw_and_prepared_v1_have_no_native_event_orchestration",
        ],
    )?;
    capabilities.set_item("static_field_program_v2", static_program_v2)?;
    let static_program_v3 = PyDict::new_bound(py);
    static_program_v3.set_item("abi_version", STATIC_FIELD_PROGRAM_V3_ABI_VERSION)?;
    static_program_v3.set_item(
        "descriptor_version",
        STATIC_FIELD_PROGRAM_V3_DESCRIPTOR_VERSION,
    )?;
    static_program_v3.set_item(
        "descriptor_schema",
        "digest-attested ordered terms referencing one optional canonical v2 analytical descriptor and deep-owned rectilinear maps",
    )?;
    static_program_v3.set_item(
        "opcode_types",
        [
            "uniform",
            "glaser_round_lens",
            "ideal_parallel_plate_gap",
            "ideal_magnetic_multipole",
            "rectilinear_map",
        ],
    )?;
    static_program_v3.set_item("map_interpolation", "componentwise_trilinear")?;
    static_program_v3.set_item("map_layout", "c_order_xyz_z_fastest_component_major")?;
    static_program_v3.set_item("map_out_of_bounds", ["error", "zero", "clamp"])?;
    static_program_v3.set_item(
        "maximum_opcode_count",
        STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT,
    )?;
    static_program_v3.set_item("maximum_map_count", STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT)?;
    static_program_v3.set_item(
        "maximum_encoded_map_bytes",
        STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES,
    )?;
    static_program_v3.set_item("source_and_encoded_map_digests", true)?;
    static_program_v3.set_item("attest_callable", "attest_static_field_program_v3")?;
    let resident_session_v3 = PyDict::new_bound(py);
    resident_session_v3.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V3_VERSION)?;
    resident_session_v3.set_item("create_callable", "create_native_transport_session_v3")?;
    resident_session_v3.set_item("advance_callable", "advance_native_transport_session_v3")?;
    resident_session_v3.set_item("info_callable", "native_transport_session_v3_info")?;
    resident_session_v3.set_item("close_callable", "close_native_transport_session_v3")?;
    resident_session_v3.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    resident_session_v3.set_item("cuda_available", cuda_available)?;
    resident_session_v3.set_item("backend_fallback", false)?;
    resident_session_v3.set_item("precision_fallback", false)?;
    resident_session_v3.set_item("precisions", ["float64", "float32", "mixed_float32_fields"])?;
    resident_session_v3.set_item("integrators", ["boris", "higuera_cary"])?;
    resident_session_v3.set_item("fixed_step_only", true)?;
    resident_session_v3.set_item("immutable_map_residency", true)?;
    resident_session_v3.set_item("map_upload_count_cuda", 1)?;
    resident_session_v3.set_item("map_upload_count_cpu", 0)?;
    resident_session_v3.set_item("active_call_map_transfer_count", 0)?;
    resident_session_v3.set_item(
        "geometry_and_lifecycle_contract",
        NATIVE_TRANSPORT_SESSION_V2_VERSION,
    )?;
    resident_session_v3.set_item(
        "event_kinds",
        [
            "observation_plane_hit",
            "aperture_intersection",
            "domain_exit",
            "time_limit",
        ],
    )?;
    static_program_v3.set_item("resident_transport_session_v3", resident_session_v3)?;
    capabilities.set_item("static_field_program_v3", static_program_v3)?;
    let time_transport = PyDict::new_bound(py);
    time_transport.set_item("contract_version", "time_dependent_transport.v1")?;
    time_transport.set_item(
        "create_callable",
        "create_time_dependent_transport_session_v1",
    )?;
    time_transport.set_item("owner_class", "TimeDependentTransportSessionV1")?;
    time_transport.set_item(
        "backends",
        if cuda_available {
            vec!["cpu", "cuda"]
        } else {
            vec!["cpu"]
        },
    )?;
    let time_field_precisions = PyDict::new_bound(py);
    time_field_precisions.set_item("cpu", ["float64"])?;
    if cuda_available {
        time_field_precisions.set_item("cuda", ["float64", "float32"])?;
    }
    time_transport.set_item("field_precisions", time_field_precisions)?;
    time_transport.set_item("particle_state_precision", "float64")?;
    time_transport.set_item("time_precision", "float64")?;
    time_transport.set_item("phase_precision", "float64")?;
    time_transport.set_item("ordered_static_and_phasor_terms", true)?;
    time_transport.set_item("geometry_events", true)?;
    time_transport.set_item("trajectory_retention", true)?;
    time_transport.set_item("backend_fallback", false)?;
    capabilities.set_item("time_dependent_transport_v1", time_transport)?;
    report.set_item("field_model_capabilities", capabilities)?;
    let precision_contracts = PyDict::new_bound(py);
    for precision in [
        Precision::Float64,
        Precision::Float32,
        Precision::MixedFloat32Fields,
    ] {
        let contract = PyDict::new_bound(py);
        contract.set_item("state_precision", precision.state_precision())?;
        contract.set_item("field_precision", precision.field_precision())?;
        contract.set_item("diagnostics_precision", "float64")?;
        contract.set_item("contract", precision.precision_contract())?;
        precision_contracts.set_item(precision.as_str(), contract)?;
    }
    report.set_item("precision_contracts", precision_contracts)?;
    Ok(report.into_py(py))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    positions,
    momenta,
    electric_field,
    magnetic_field,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn run_uniform_fields(
    py: Python<'_>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    electric_field: (f64, f64, f64),
    magnetic_field: (f64, f64, f64),
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let fields = UniformFields {
        electric_v_per_m: [electric_field.0, electric_field.1, electric_field.2],
        magnetic_t: [magnetic_field.0, magnetic_field.1, magnetic_field.2],
    };
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };

    let normalized_backend = backend.to_ascii_lowercase();
    let requested_backend = normalized_backend.clone();
    let outcome = match normalized_backend.as_str() {
        "cpu" => py.allow_threads(move || {
            run_uniform_cpu_with_precision(particles, fields, config, integrator, precision)
        }),
        "cuda" | "gpu" => py.allow_threads(move || {
            run_uniform_cuda_with_precision(
                particles,
                fields,
                config,
                integrator,
                precision,
                device_index,
            )
        }),
        "auto" => {
            let cuda_selection = match cuda_device_count() {
                Ok(count) if count > 0 => Ok(()),
                Ok(_) => Err("CUDA runtime reported no visible devices".to_owned()),
                Err(error) => Err(error.to_string()),
            };
            match cuda_selection {
                Ok(()) => py.allow_threads(move || {
                    run_uniform_cuda_with_precision(
                        particles,
                        fields,
                        config,
                        integrator,
                        precision,
                        device_index,
                    )
                }),
                Err(reason) => py
                    .allow_threads(move || {
                        run_uniform_cpu_with_precision(
                            particles, fields, config, integrator, precision,
                        )
                    })
                    .map(|mut cpu_outcome| {
                        cpu_outcome.metadata.backend_requested = "auto".to_owned();
                        cpu_outcome.metadata.selection_reason = format!(
                            "auto selected CPU {} because CUDA {} was unavailable: {reason}",
                            precision.as_str(),
                            precision.as_str()
                        );
                        cpu_outcome
                    }),
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
            )))
        }
    }
    .map_err(to_python_error)?;

    let mut outcome = outcome;
    if requested_backend != "auto" {
        outcome.metadata.backend_requested = requested_backend;
        if backend.eq_ignore_ascii_case("gpu") {
            outcome.metadata.selection_reason = format!(
                "GPU alias resolved to explicit CUDA {} backend; {}",
                precision.as_str(),
                outcome.metadata.selection_reason
            );
        }
    } else if outcome.metadata.backend_used.as_str() == "cuda" {
        outcome.metadata.backend_requested = "auto".to_owned();
        outcome.metadata.selection_reason = format!(
            "auto selected CUDA {} because a compatible device was available; {}",
            precision.as_str(),
            outcome.metadata.selection_reason
        );
    }
    outcome_to_python(py, outcome)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    positions,
    momenta,
    peak_magnetic_field,
    center,
    characteristic_length,
    validity_radius,
    validity_axial_domain,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn run_glaser_fields(
    py: Python<'_>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    peak_magnetic_field: f64,
    center: (f64, f64, f64),
    characteristic_length: f64,
    validity_radius: f64,
    validity_axial_domain: (f64, f64),
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let field = GlaserMagneticField {
        peak_magnetic_t: peak_magnetic_field,
        center_m: [center.0, center.1, center.2],
        characteristic_length_m: characteristic_length,
        validity_radius_m: validity_radius,
        validity_z_m: [validity_axial_domain.0, validity_axial_domain.1],
    };
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };

    let normalized_backend = backend.to_ascii_lowercase();
    let requested_backend = normalized_backend.clone();
    let outcome = match normalized_backend.as_str() {
        "cpu" => py.allow_threads(move || {
            run_glaser_cpu_with_precision(particles, field, config, integrator, precision)
        }),
        "cuda" | "gpu" => py.allow_threads(move || {
            run_glaser_cuda_with_precision(
                particles,
                field,
                config,
                integrator,
                precision,
                device_index,
            )
        }),
        "auto" => {
            let cuda_selection = match cuda_device_count() {
                Ok(count) if count > 0 => Ok(()),
                Ok(_) => Err("CUDA runtime reported no visible devices".to_owned()),
                Err(error) => Err(error.to_string()),
            };
            match cuda_selection {
                Ok(()) => py.allow_threads(move || {
                    run_glaser_cuda_with_precision(
                        particles,
                        field,
                        config,
                        integrator,
                        precision,
                        device_index,
                    )
                }),
                Err(reason) => py
                    .allow_threads(move || {
                        run_glaser_cpu_with_precision(
                            particles, field, config, integrator, precision,
                        )
                    })
                    .map(|mut cpu_outcome| {
                        cpu_outcome.metadata.backend_requested = "auto".to_owned();
                        cpu_outcome.metadata.selection_reason = format!(
                            "auto selected CPU {} because CUDA {} was unavailable: {reason}",
                            precision.as_str(),
                            precision.as_str()
                        );
                        cpu_outcome
                    }),
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
            )))
        }
    }
    .map_err(to_python_error)?;

    let mut outcome = outcome;
    if requested_backend != "auto" {
        outcome.metadata.backend_requested = requested_backend;
        if backend.eq_ignore_ascii_case("gpu") {
            outcome.metadata.selection_reason = format!(
                "GPU alias resolved to explicit CUDA {} backend; {}",
                precision.as_str(),
                outcome.metadata.selection_reason
            );
        }
    } else if outcome.metadata.backend_used.as_str() == "cuda" {
        outcome.metadata.backend_requested = "auto".to_owned();
        outcome.metadata.selection_reason = format!(
            "auto selected CUDA {} because a compatible device was available; {}",
            precision.as_str(),
            outcome.metadata.selection_reason
        );
    }
    outcome_to_python(py, outcome)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    positions,
    momenta,
    electric_field,
    magnetic_field,
    glaser_fields,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    remainder_dt_s = 0.0,
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn run_static_field_program_v1(
    py: Python<'_>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    electric_field: (f64, f64, f64),
    magnetic_field: (f64, f64, f64),
    glaser_fields: Vec<PyGlaserField>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    remainder_dt_s: f64,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let uniform = UniformFields {
        electric_v_per_m: [electric_field.0, electric_field.1, electric_field.2],
        magnetic_t: [magnetic_field.0, magnetic_field.1, magnetic_field.2],
    };
    let glaser_fields = glaser_fields
        .into_iter()
        .map(
            |(
                peak_magnetic_t,
                center_m,
                characteristic_length_m,
                validity_radius_m,
                validity_z_m,
            )| GlaserMagneticField {
                peak_magnetic_t,
                center_m: [center_m.0, center_m.1, center_m.2],
                characteristic_length_m,
                validity_radius_m,
                validity_z_m: [validity_z_m.0, validity_z_m.1],
            },
        )
        .collect::<Vec<_>>();
    let glaser_field_count = glaser_fields.len();
    let program = StaticFieldProgram::new(uniform, glaser_fields);
    program.validate().map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };

    let normalized_backend = backend.to_ascii_lowercase();
    let requested_backend = normalized_backend.clone();
    let outcome = match normalized_backend.as_str() {
        "cpu" => py.allow_threads(move || {
            run_static_field_program_cpu_with_remainder(
                particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                precision,
            )
        }),
        "cuda" | "gpu" => py.allow_threads(move || {
            run_static_field_program_cuda_with_precision(
                particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                precision,
                device_index,
            )
        }),
        "auto" => {
            let cuda_selection = match cuda_device_count() {
                Ok(count) if count > 0 => Ok(()),
                Ok(_) => Err("CUDA runtime reported no visible devices".to_owned()),
                Err(error) => Err(error.to_string()),
            };
            match cuda_selection {
                Ok(()) => py.allow_threads(move || {
                    run_static_field_program_cuda_with_precision(
                        particles,
                        program,
                        config,
                        remainder_dt_s,
                        integrator,
                        precision,
                        device_index,
                    )
                }),
                Err(reason) => py
                    .allow_threads(move || {
                        run_static_field_program_cpu_with_remainder(
                            particles,
                            program,
                            config,
                            remainder_dt_s,
                            integrator,
                            precision,
                        )
                    })
                    .map(|mut cpu_outcome| {
                        cpu_outcome.metadata.backend_requested = "auto".to_owned();
                        cpu_outcome.metadata.selection_reason = format!(
                            "auto selected CPU {} static-field-program backend because CUDA was unavailable: {reason}; {}",
                            precision.as_str(), cpu_outcome.metadata.selection_reason
                        );
                        cpu_outcome
                    }),
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
            )))
        }
    }
    .map_err(to_python_error)?;

    let mut outcome = outcome;
    if requested_backend != "auto" {
        outcome.metadata.backend_requested = requested_backend;
        if backend.eq_ignore_ascii_case("gpu") {
            outcome.metadata.selection_reason = format!(
                "GPU alias resolved to explicit CUDA {} static-field-program backend; {}",
                precision.as_str(),
                outcome.metadata.selection_reason
            );
        }
    } else if outcome.metadata.backend_used.as_str() == "cuda" {
        outcome.metadata.backend_requested = "auto".to_owned();
        outcome.metadata.selection_reason = format!(
            "auto selected CUDA {} static-field-program backend because a compatible device was available; {}",
            precision.as_str(), outcome.metadata.selection_reason
        );
    }
    static_program_outcome_to_python(py, outcome, glaser_field_count, remainder_dt_s)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    positions,
    momenta,
    program,
    descriptor_version,
    payload_sha256,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    remainder_dt_s = 0.0,
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn run_static_field_program_v2(
    py: Python<'_>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    program: &Bound<'_, PyDict>,
    descriptor_version: &str,
    payload_sha256: &str,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    remainder_dt_s: f64,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let ParsedStaticFieldProgramV2 {
        program,
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        uniform_count,
        glaser_count,
        gap_count,
        multipole_count,
    } = parse_static_field_program_v2(py, program)?;
    if descriptor_version != parsed_descriptor_version {
        return Err(PyValueError::new_err(format!(
            "explicit descriptor_version `{descriptor_version}` does not match program descriptor `{parsed_descriptor_version}`"
        )));
    }
    if payload_sha256 != parsed_payload_sha256 {
        return Err(PyValueError::new_err(format!(
            "explicit payload_sha256 `{payload_sha256}` does not match verified program digest `{parsed_payload_sha256}`"
        )));
    }
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };

    let normalized_backend = backend.to_ascii_lowercase();
    let requested_backend = normalized_backend.clone();
    let outcome = match normalized_backend.as_str() {
        "cpu" => py.allow_threads(move || {
            run_static_field_program_v2_cpu_with_precision(
                particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                precision,
            )
        }),
        "cuda" | "gpu" => py.allow_threads(move || {
            run_static_field_program_v2_cuda_with_precision(
                particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                precision,
                device_index,
            )
        }),
        "auto" => {
            let cuda_selection = match cuda_device_count() {
                Ok(count) if count > 0 => Ok(()),
                Ok(_) => Err("CUDA runtime reported no visible devices".to_owned()),
                Err(error) => Err(error.to_string()),
            };
            match cuda_selection {
                Ok(()) => py.allow_threads(move || {
                    run_static_field_program_v2_cuda_with_precision(
                        particles,
                        program,
                        config,
                        remainder_dt_s,
                        integrator,
                        precision,
                        device_index,
                    )
                }),
                Err(reason) => py
                    .allow_threads(move || {
                        run_static_field_program_v2_cpu_with_precision(
                            particles,
                            program,
                            config,
                            remainder_dt_s,
                            integrator,
                            precision,
                        )
                    })
                    .map(|mut cpu_outcome| {
                        cpu_outcome.metadata.backend_requested = "auto".to_owned();
                        cpu_outcome.metadata.selection_reason = format!(
                            "auto selected CPU {} static-field-program-v2 backend because CUDA was unavailable: {reason}; {}",
                            precision.as_str(), cpu_outcome.metadata.selection_reason
                        );
                        cpu_outcome
                    }),
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
            )))
        }
    }
    .map_err(to_python_error)?;

    let mut outcome = outcome;
    if requested_backend != "auto" {
        outcome.metadata.backend_requested = requested_backend;
        if backend.eq_ignore_ascii_case("gpu") {
            outcome.metadata.selection_reason = format!(
                "GPU alias resolved to explicit CUDA {} static-field-program-v2 backend; {}",
                precision.as_str(),
                outcome.metadata.selection_reason
            );
        }
    } else if outcome.metadata.backend_used.as_str() == "cuda" {
        outcome.metadata.backend_requested = "auto".to_owned();
        outcome.metadata.selection_reason = format!(
            "auto selected CUDA {} static-field-program-v2 backend because a compatible device was available; {}",
            precision.as_str(), outcome.metadata.selection_reason
        );
    }
    static_program_v2_outcome_to_python(
        py,
        outcome,
        parsed_descriptor_version,
        parsed_payload_sha256,
        opcode_order,
        source_field_names,
        [uniform_count, glaser_count, gap_count, multipole_count],
        remainder_dt_s,
    )
}

fn prepared_v2_metadata_to_python<'py>(
    py: Python<'py>,
    attestation: &PreparedV2Attestation,
    info: PreparedStaticFieldProgramV2Info,
) -> PyResult<Bound<'py, PyDict>> {
    let metadata = PyDict::new_bound(py);
    metadata.set_item("prepared_execution_contract_version", info.contract_version)?;
    metadata.set_item("descriptor_version", &attestation.descriptor_version)?;
    metadata.set_item("payload_sha256", &attestation.payload_sha256)?;
    metadata.set_item("program_payload_sha256", &attestation.payload_sha256)?;
    metadata.set_item("descriptor_digest_verified", true)?;
    metadata.set_item("field_model", "static_field_program_v2")?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_V2_ABI_VERSION)?;
    metadata.set_item("field_term_count", attestation.opcode_order.len())?;
    metadata.set_item("program_order_preserved", true)?;
    metadata.set_item("backend_requested", &attestation.backend_requested)?;
    metadata.set_item("backend_used", info.backend_used)?;
    metadata.set_item("precision", attestation.precision.as_str())?;
    metadata.set_item("state_precision", attestation.precision.state_precision())?;
    metadata.set_item("field_precision", attestation.precision.field_precision())?;
    metadata.set_item("integrator", attestation.integrator.as_str())?;
    metadata.set_item("device_index", attestation.device_index)?;
    metadata.set_item("immutable_program", true)?;
    metadata.set_item("particle_call_semantics", "stateless")?;
    metadata.set_item("program_memory_location", info.program_memory_location)?;
    metadata.set_item("cross_call_program_residency", true)?;
    metadata.set_item(
        "cross_call_state_workspace_residency",
        info.cross_call_state_workspace_residency,
    )?;
    metadata.set_item("cross_call_particle_state_residency", false)?;
    metadata.set_item("native_event_orchestration", false)?;
    metadata.set_item("descriptor_upload_count", info.descriptor_upload_count)?;
    metadata.set_item("invocation_count", info.invocation_count)?;
    metadata.set_item("release_count", info.release_count)?;
    metadata.set_item("released", info.released)?;
    metadata.set_item("workspace_capacity", info.workspace_capacity)?;
    metadata.set_item("workspace_growth_count", info.workspace_growth_count)?;
    metadata.set_item("descriptor_resident_bytes", info.descriptor_resident_bytes)?;
    metadata.set_item("opcode_count", attestation.opcode_order.len())?;
    metadata.set_item("opcode_order", &attestation.opcode_order)?;
    metadata.set_item("source_field_names", &attestation.source_field_names)?;
    metadata.set_item("uniform_field_count", attestation.typed_counts[0])?;
    metadata.set_item("glaser_field_count", attestation.typed_counts[1])?;
    metadata.set_item(
        "parallel_plate_gap_field_count",
        attestation.typed_counts[2],
    )?;
    metadata.set_item(
        "magnetic_multipole_field_count",
        attestation.typed_counts[3],
    )?;
    Ok(metadata)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    program,
    descriptor_version,
    payload_sha256,
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn prepare_static_field_program_v2(
    py: Python<'_>,
    program: &Bound<'_, PyDict>,
    descriptor_version: &str,
    payload_sha256: &str,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let ParsedStaticFieldProgramV2 {
        program,
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        uniform_count,
        glaser_count,
        gap_count,
        multipole_count,
    } = parse_static_field_program_v2(py, program)?;
    if descriptor_version != parsed_descriptor_version {
        return Err(PyValueError::new_err(format!(
            "explicit descriptor_version `{descriptor_version}` does not match program descriptor `{parsed_descriptor_version}`"
        )));
    }
    if payload_sha256 != parsed_payload_sha256 {
        return Err(PyValueError::new_err(format!(
            "explicit payload_sha256 `{payload_sha256}` does not match verified program digest `{parsed_payload_sha256}`"
        )));
    }
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let backend_requested = backend.to_ascii_lowercase();
    let runtime_backend = backend_requested.clone();
    let runtime = py
        .allow_threads(move || {
            PreparedStaticFieldProgramV2::new(
                program,
                &runtime_backend,
                precision,
                integrator,
                device_index,
            )
        })
        .map_err(to_python_error)?;
    let info = runtime.info().map_err(to_python_error)?;
    let attestation = PreparedV2Attestation {
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        typed_counts: [uniform_count, glaser_count, gap_count, multipole_count],
        backend_requested,
        precision,
        integrator,
        device_index,
    };
    let metadata = prepared_v2_metadata_to_python(py, &attestation, info)?;
    let handle = Py::new(
        py,
        PyPreparedStaticFieldProgramV2 {
            inner: Arc::new(Mutex::new(runtime)),
            attestation,
        },
    )?;
    let result = PyDict::new_bound(py);
    result.set_item("handle", handle)?;
    result.set_item("metadata", metadata)?;
    Ok(result.into_py(py))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    handle,
    positions,
    momenta,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    remainder_dt_s = 0.0
))]
fn run_prepared_static_field_program_v2(
    py: Python<'_>,
    handle: Py<PyPreparedStaticFieldProgramV2>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    remainder_dt_s: f64,
) -> PyResult<PyObject> {
    let (inner, attestation) = {
        let handle_ref = handle.borrow(py);
        (handle_ref.inner.clone(), handle_ref.attestation.clone())
    };
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };
    let (outcome, info) = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "prepared static field program v2 mutex was poisoned".to_owned(),
                )
            })?;
            let outcome = runtime.run(particles, config, remainder_dt_s)?;
            let info = runtime.info()?;
            Ok::<_, SimulationError>((outcome, info))
        })
        .map_err(to_python_error)?;
    let result = static_program_v2_outcome_to_python(
        py,
        outcome,
        attestation.descriptor_version.clone(),
        attestation.payload_sha256.clone(),
        attestation.opcode_order.clone(),
        attestation.source_field_names.clone(),
        attestation.typed_counts,
        remainder_dt_s,
    )?;
    let result_dict = result.bind(py).downcast::<PyDict>()?;
    let metadata = result_dict
        .get_item("metadata")?
        .ok_or_else(|| PyRuntimeError::new_err("native prepared result omitted metadata"))?;
    let metadata = metadata.downcast::<PyDict>()?;
    for (key, value) in prepared_v2_metadata_to_python(py, &attestation, info)?.iter() {
        metadata.set_item(key, value)?;
    }
    metadata.set_item("program_submission_mode", "prepared_handle")?;
    metadata.set_item("prepared_handle_used", true)?;
    metadata.set_item("raw_batch_call", false)?;
    metadata.set_item("program_prepared_once", true)?;
    metadata.set_item("cross_call_program_residency", true)?;
    metadata.set_item("cross_call_particle_state_residency", false)?;
    metadata.set_item(
        "program_nonclaims",
        [
            "no_cross_call_particle_state_residency",
            "no_native_event_orchestration",
        ],
    )?;
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn release_prepared_static_field_program_v2(
    py: Python<'_>,
    handle: Py<PyPreparedStaticFieldProgramV2>,
) -> PyResult<PyObject> {
    let (inner, attestation) = {
        let handle_ref = handle.borrow(py);
        (handle_ref.inner.clone(), handle_ref.attestation.clone())
    };
    let (already_released, info) = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "prepared static field program v2 mutex was poisoned".to_owned(),
                )
            })?;
            let already_released = runtime.release()?;
            let info = runtime.info()?;
            Ok::<_, SimulationError>((already_released, info))
        })
        .map_err(to_python_error)?;
    let metadata = prepared_v2_metadata_to_python(py, &attestation, info)?;
    metadata.set_item("released", true)?;
    metadata.set_item("already_released", already_released)?;
    metadata.set_item(
        "cleanup_status",
        if already_released {
            "already_released"
        } else {
            "released"
        },
    )?;
    Ok(metadata.into_py(py))
}

fn native_transport_state_name(state: NativeTransportSessionState) -> &'static str {
    match state {
        NativeTransportSessionState::Ready => "ready",
        NativeTransportSessionState::Active => "active",
        NativeTransportSessionState::Completed => "completed",
        NativeTransportSessionState::Failed => "failed",
        NativeTransportSessionState::Closed => "closed",
    }
}

#[allow(clippy::too_many_arguments)]
fn native_transport_info_to_python<'py>(
    py: Python<'py>,
    attestation: &PreparedV2Attestation,
    info: NativeTransportSessionInfo,
    state: NativeTransportSessionState,
    event_count: usize,
    observation_plane_event_count: usize,
    precision_defaulted: bool,
    observation_plane_count: usize,
    event_capacity: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let metadata = PyDict::new_bound(py);
    metadata.set_item("contract_version", NATIVE_TRANSPORT_SESSION_VERSION)?;
    metadata.set_item("descriptor_version", &attestation.descriptor_version)?;
    metadata.set_item("payload_sha256", &attestation.payload_sha256)?;
    metadata.set_item("descriptor_digest_verified", true)?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_V2_ABI_VERSION)?;
    metadata.set_item("backend_requested", &attestation.backend_requested)?;
    metadata.set_item(
        "backend_used",
        match info.backend {
            NativeTransportSessionBackend::Cpu => "cpu",
            NativeTransportSessionBackend::Cuda { .. } => "cuda",
        },
    )?;
    metadata.set_item(
        "device_index",
        match info.backend {
            NativeTransportSessionBackend::Cpu => None,
            NativeTransportSessionBackend::Cuda { device_index } => Some(device_index),
        },
    )?;
    metadata.set_item("precision", info.precision.as_str())?;
    metadata.set_item("state_precision", info.precision.state_precision())?;
    metadata.set_item("field_precision", info.precision.field_precision())?;
    metadata.set_item("precision_defaulted", precision_defaulted)?;
    metadata.set_item(
        "precision_default_policy",
        "explicit precision wins; omitted precision selects float32 on CUDA/GPU and float64 on CPU",
    )?;
    metadata.set_item("integrator", attestation.integrator.as_str())?;
    metadata.set_item("state", native_transport_state_name(state))?;
    metadata.set_item("particle_count", info.particle_count)?;
    metadata.set_item("resident_state_bytes", info.resident_state_bytes)?;
    metadata.set_item("state_upload_count", info.state_upload_count)?;
    metadata.set_item("state_download_count", info.state_download_count)?;
    metadata.set_item("advance_call_count", info.advance_call_count)?;
    metadata.set_item("advanced_steps", info.advanced_steps)?;
    metadata.set_item("event_count", event_count)?;
    metadata.set_item(
        "observation_plane_event_count",
        observation_plane_event_count,
    )?;
    metadata.set_item("observation_plane_count", observation_plane_count)?;
    metadata.set_item("event_capacity", event_capacity)?;
    metadata.set_item("resident_event_bytes", info.resident_event_bytes)?;
    metadata.set_item(
        "event_descriptor_upload_count",
        info.event_descriptor_upload_count,
    )?;
    metadata.set_item("event_download_count", info.event_download_count)?;
    metadata.set_item("event_overflow_count", info.event_overflow_count)?;
    metadata.set_item("cross_call_program_residency", true)?;
    metadata.set_item("cross_call_particle_state_residency", true)?;
    metadata.set_item("native_event_orchestration", true)?;
    if observation_plane_count == 0 {
        metadata.set_item("event_kinds", ["time_limit"])?;
    } else {
        metadata.set_item("event_kinds", ["observation_plane_hit", "time_limit"])?;
    }
    metadata.set_item("terminal_state_download_only", true)?;
    metadata.set_item(
        "intermediate_event_delivery",
        "compact observation events may be delivered without a full particle-state download",
    )?;
    metadata.set_item("opcode_order", &attestation.opcode_order)?;
    metadata.set_item("source_field_names", &attestation.source_field_names)?;
    metadata.set_item("uniform_field_count", attestation.typed_counts[0])?;
    metadata.set_item("glaser_field_count", attestation.typed_counts[1])?;
    metadata.set_item(
        "parallel_plate_gap_field_count",
        attestation.typed_counts[2],
    )?;
    metadata.set_item(
        "magnetic_multipole_field_count",
        attestation.typed_counts[3],
    )?;
    metadata.set_item(
        "nonclaims",
        [
            "no_aperture_events",
            "no_adaptive_stepping",
            "no_trajectory_retention",
            "no_multi_gpu_scheduling",
            "no_checkpoint_or_restart",
        ],
    )?;
    Ok(metadata)
}

fn native_transport_events_to_python<'py>(
    py: Python<'py>,
    events: &[NativeTransportEvent],
    observation_planes: &[NativeTransportObservationPlane],
) -> PyResult<Bound<'py, PyList>> {
    let result = PyList::empty_bound(py);
    for event in events {
        let item = PyDict::new_bound(py);
        item.set_item("sequence", event.sequence)?;
        item.set_item("particle_index", event.particle_index)?;
        match event.kind {
            crate::transport_session::NativeTransportEventKind::TimeLimit => {
                item.set_item("kind", "time_limit")?;
            }
            crate::transport_session::NativeTransportEventKind::ObservationPlane {
                plane_index,
            } => {
                let plane = observation_planes.get(plane_index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "native transport observation event references unknown plane index {plane_index}"
                    ))
                })?;
                item.set_item("kind", "observation_plane_hit")?;
                item.set_item("component_name", &plane.name)?;
                let offset = [
                    event.position_m[0] - plane.origin_m[0],
                    event.position_m[1] - plane.origin_m[1],
                    event.position_m[2] - plane.origin_m[2],
                ];
                item.set_item(
                    "local_position_m",
                    (
                        offset[0] * plane.u_axis[0]
                            + offset[1] * plane.u_axis[1]
                            + offset[2] * plane.u_axis[2],
                        offset[0] * plane.v_axis[0]
                            + offset[1] * plane.v_axis[1]
                            + offset[2] * plane.v_axis[2],
                        offset[0] * plane.normal[0]
                            + offset[1] * plane.normal[1]
                            + offset[2] * plane.normal[2],
                    ),
                )?;
                item.set_item("plane_index", plane_index)?;
                item.set_item("reason", "plane_crossing")?;
                item.set_item("policy", "record")?;
            }
        }
        item.set_item("time_s", event.time_s)?;
        item.set_item(
            "position_m",
            (
                event.position_m[0],
                event.position_m[1],
                event.position_m[2],
            ),
        )?;
        item.set_item(
            "momentum_kg_m_s",
            (
                event.momentum_kg_m_s[0],
                event.momentum_kg_m_s[1],
                event.momentum_kg_m_s[2],
            ),
        )?;
        result.append(item)?;
    }
    Ok(result)
}

fn observation_plane_event_count(events: &[NativeTransportEvent]) -> usize {
    events
        .iter()
        .filter(|event| {
            matches!(
                event.kind,
                crate::transport_session::NativeTransportEventKind::ObservationPlane { .. }
            )
        })
        .count()
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    program,
    descriptor_version,
    payload_sha256,
    positions,
    momenta,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    backend = "cpu",
    precision = None,
    device_index = 0,
    integrator = "boris",
    observation_planes = None,
    event_capacity = 0
))]
fn create_native_transport_session_v1(
    py: Python<'_>,
    program: &Bound<'_, PyDict>,
    descriptor_version: &str,
    payload_sha256: &str,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    backend: &str,
    precision: Option<&str>,
    device_index: usize,
    integrator: &str,
    observation_planes: Option<&Bound<'_, PyList>>,
    event_capacity: usize,
) -> PyResult<PyObject> {
    let ParsedStaticFieldProgramV2 {
        program,
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        uniform_count,
        glaser_count,
        gap_count,
        multipole_count,
    } = parse_static_field_program_v2(py, program)?;
    if descriptor_version != parsed_descriptor_version {
        return Err(PyValueError::new_err(format!(
            "explicit descriptor_version `{descriptor_version}` does not match program descriptor `{parsed_descriptor_version}`"
        )));
    }
    if payload_sha256 != parsed_payload_sha256 {
        return Err(PyValueError::new_err(format!(
            "explicit payload_sha256 `{payload_sha256}` does not match verified program digest `{parsed_payload_sha256}`"
        )));
    }
    let backend_requested = backend.to_ascii_lowercase();
    let runtime_backend = match backend_requested.as_str() {
        "cpu" => NativeTransportSessionBackend::Cpu,
        "cuda" | "gpu" => NativeTransportSessionBackend::Cuda { device_index },
        "auto" => {
            return Err(PyValueError::new_err(
                "native transport sessions require explicit cpu, cuda, or gpu backend; auto is unsupported",
            ))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown native transport session backend `{backend}`; expected cpu, cuda, or gpu"
            )))
        }
    };
    let precision_defaulted = precision.is_none();
    let precision = match precision {
        Some(value) => value.parse::<Precision>().map_err(to_python_error)?,
        None => match runtime_backend {
            NativeTransportSessionBackend::Cpu => Precision::Float64,
            NativeTransportSessionBackend::Cuda { .. } => Precision::Float32,
        },
    };
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let (observation_planes, _) =
        parse_native_transport_observation_planes(observation_planes, event_capacity)?;
    let observation_plane_frames = observation_planes.clone();
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };
    let descriptor = NativeTransportSessionDescriptor {
        program,
        backend: runtime_backend,
        precision,
        integrator,
        particles,
        config,
    };
    let runtime = py
        .allow_threads(move || {
            if observation_planes.is_empty() {
                NativeTransportSession::new(descriptor)
            } else {
                NativeTransportSession::new_with_observation_planes(
                    descriptor,
                    observation_planes,
                    event_capacity,
                )
            }
        })
        .map_err(to_python_error)?;
    let info = runtime.info().map_err(to_python_error)?;
    let state = runtime.state();
    let attestation = PreparedV2Attestation {
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        typed_counts: [uniform_count, glaser_count, gap_count, multipole_count],
        backend_requested,
        precision,
        integrator,
        device_index,
    };
    let initial_events = runtime.events().to_vec();
    let initial_event_count = initial_events.len();
    let metadata = native_transport_info_to_python(
        py,
        &attestation,
        info,
        state,
        initial_event_count,
        observation_plane_event_count(&initial_events),
        precision_defaulted,
        observation_plane_frames.len(),
        event_capacity,
    )?;
    let handle = Py::new(
        py,
        PyNativeTransportSessionV1 {
            inner: Arc::new(Mutex::new(runtime)),
            attestation,
            precision_defaulted,
            observation_planes: observation_plane_frames.clone(),
            event_capacity,
        },
    )?;
    let result = PyDict::new_bound(py);
    result.set_item("handle", handle)?;
    result.set_item("metadata", metadata)?;
    result.set_item(
        "events",
        native_transport_events_to_python(py, &initial_events, &observation_plane_frames)?,
    )?;
    result.set_item(
        "new_events",
        native_transport_events_to_python(py, &initial_events, &observation_plane_frames)?,
    )?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle, steps))]
fn advance_native_transport_session_v1(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV1>,
    steps: u64,
) -> PyResult<PyObject> {
    let (inner, attestation, precision_defaulted, observation_planes, event_capacity) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.clone(),
            handle_ref.event_capacity,
        )
    };
    let (advance, state, info, particles, events, new_events) = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session mutex was poisoned".to_owned(),
                )
            })?;
            let event_count_before = runtime.events().len();
            let advance = runtime.advance(steps)?;
            let state = runtime.state();
            let info = runtime.info()?;
            let particles = if advance.completed {
                Some(runtime.particles()?)
            } else {
                None
            };
            let events = runtime.events().to_vec();
            let new_events = events[event_count_before..].to_vec();
            Ok::<_, SimulationError>((advance, state, info, particles, events, new_events))
        })
        .map_err(to_python_error)?;
    let result = PyDict::new_bound(py);
    result.set_item("advanced_steps", advance.advanced_steps)?;
    result.set_item("completed", advance.completed)?;
    result.set_item("state", native_transport_state_name(state))?;
    result.set_item(
        "metadata",
        native_transport_info_to_python(
            py,
            &attestation,
            info,
            state,
            events.len(),
            observation_plane_event_count(&events),
            precision_defaulted,
            observation_planes.len(),
            event_capacity,
        )?,
    )?;
    result.set_item(
        "events",
        native_transport_events_to_python(py, &events, &observation_planes)?,
    )?;
    result.set_item(
        "new_events",
        native_transport_events_to_python(py, &new_events, &observation_planes)?,
    )?;
    if let Some(particles) = particles {
        result.set_item(
            "positions",
            particles
                .positions_aos()
                .into_iter()
                .map(|value| (value[0], value[1], value[2]))
                .collect::<Vec<_>>(),
        )?;
        result.set_item(
            "momenta",
            particles
                .momenta_aos()
                .into_iter()
                .map(|value| (value[0], value[1], value[2]))
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn native_transport_session_v1_info(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV1>,
) -> PyResult<PyObject> {
    let (inner, attestation, precision_defaulted, observation_plane_count, event_capacity) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.len(),
            handle_ref.event_capacity,
        )
    };
    let (info, state, event_count, observation_event_count) = py
        .allow_threads(move || {
            let runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session mutex was poisoned".to_owned(),
                )
            })?;
            let events = runtime.events();
            Ok::<_, SimulationError>((
                runtime.info()?,
                runtime.state(),
                events.len(),
                observation_plane_event_count(events),
            ))
        })
        .map_err(to_python_error)?;
    Ok(native_transport_info_to_python(
        py,
        &attestation,
        info,
        state,
        event_count,
        observation_event_count,
        precision_defaulted,
        observation_plane_count,
        event_capacity,
    )?
    .into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn close_native_transport_session_v1(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV1>,
) -> PyResult<PyObject> {
    let inner = {
        let handle_ref = handle.borrow(py);
        handle_ref.inner.clone()
    };
    let already_closed = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session mutex was poisoned".to_owned(),
                )
            })?;
            runtime.close()
        })
        .map_err(to_python_error)?;
    let result = PyDict::new_bound(py);
    result.set_item("contract_version", NATIVE_TRANSPORT_SESSION_VERSION)?;
    result.set_item("state", "closed")?;
    result.set_item("already_closed", already_closed)?;
    Ok(result.into_py(py))
}

pub(crate) fn native_transport_v2_state_name(state: NativeTransportSessionV2State) -> &'static str {
    match state {
        NativeTransportSessionV2State::Ready => "ready",
        NativeTransportSessionV2State::Active => "active",
        NativeTransportSessionV2State::Completed => "completed",
        NativeTransportSessionV2State::Failed => "failed",
        NativeTransportSessionV2State::Closed => "closed",
    }
}

pub(crate) fn native_transport_v2_status_name(
    status: NativeTransportParticleStatusV2,
) -> &'static str {
    match status {
        NativeTransportParticleStatusV2::Active => "active",
        NativeTransportParticleStatusV2::ApertureAbsorbed => "aperture_absorbed",
        NativeTransportParticleStatusV2::DomainExited => "domain_exit",
        NativeTransportParticleStatusV2::TimeLimit => "time_limit",
    }
}

fn native_transport_v2_direction_name(
    direction: NativeTransportCrossingDirectionV2,
) -> &'static str {
    match direction {
        NativeTransportCrossingDirectionV2::PositiveNormal => "positive_local_z",
        NativeTransportCrossingDirectionV2::NegativeNormal => "negative_local_z",
        NativeTransportCrossingDirectionV2::Tangential => "tangential",
    }
}

fn native_transport_v2_policy_name(policy: NativeTransportAperturePolicyV2) -> &'static str {
    match policy {
        NativeTransportAperturePolicyV2::Absorb => "absorb",
        NativeTransportAperturePolicyV2::RecordAndAbsorb => "record_and_absorb",
    }
}

fn native_transport_v2_domain_policy_name(
    policy: NativeTransportTrackingDomainPolicyV2,
) -> &'static str {
    match policy {
        NativeTransportTrackingDomainPolicyV2::Terminate => "terminate",
        NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove => "record_exit_and_remove",
    }
}

fn native_transport_v2_domain_shape_name(
    shape: NativeTransportTrackingDomainShapeV2,
) -> &'static str {
    match shape {
        NativeTransportTrackingDomainShapeV2::AxisAlignedBox { .. } => "axis_aligned_box",
        NativeTransportTrackingDomainShapeV2::Cylinder { .. } => "cylinder",
    }
}

fn native_transport_v2_failure_name(failure: NativeTransportSessionV2FailureKind) -> &'static str {
    match failure {
        NativeTransportSessionV2FailureKind::Capacity => "capacity",
        NativeTransportSessionV2FailureKind::Numerical => "numerical",
        NativeTransportSessionV2FailureKind::Backend => "backend",
    }
}

fn native_transport_v2_local_position(
    position_m: [f64; 3],
    origin_m: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    normal: [f64; 3],
) -> (f64, f64, f64) {
    let offset = [
        position_m[0] - origin_m[0],
        position_m[1] - origin_m[1],
        position_m[2] - origin_m[2],
    ];
    (
        offset[0] * u_axis[0] + offset[1] * u_axis[1] + offset[2] * u_axis[2],
        offset[0] * v_axis[0] + offset[1] * v_axis[1] + offset[2] * v_axis[2],
        offset[0] * normal[0] + offset[1] * normal[1] + offset[2] * normal[2],
    )
}

pub(crate) fn native_transport_v2_events_to_python<'py>(
    py: Python<'py>,
    events: &[NativeTransportEventV2],
    observation_planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    tracking_domains: &[NativeTransportTrackingDomainV2],
) -> PyResult<Bound<'py, PyList>> {
    let result = PyList::empty_bound(py);
    for event in events {
        let item = PyDict::new_bound(py);
        item.set_item("sequence", event.sequence)?;
        item.set_item("particle_index", event.particle_index)?;
        match event.kind {
            NativeTransportEventKindV2::ObservationPlane {
                plane_index,
                direction,
            } => {
                let plane = observation_planes.get(plane_index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "native transport v2 observation event references unknown plane index {plane_index}"
                    ))
                })?;
                item.set_item("kind", "observation_plane_hit")?;
                item.set_item("component_name", &plane.name)?;
                item.set_item("plane_index", plane_index)?;
                item.set_item(
                    "local_position_m",
                    native_transport_v2_local_position(
                        event.position_m,
                        plane.origin_m,
                        plane.u_axis,
                        plane.v_axis,
                        plane.normal,
                    ),
                )?;
                item.set_item(
                    "crossing_direction",
                    native_transport_v2_direction_name(direction),
                )?;
                item.set_item("policy", "record")?;
            }
            NativeTransportEventKindV2::Aperture {
                aperture_index,
                direction,
                outcome,
                policy,
            } => {
                let aperture = apertures.get(aperture_index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "native transport v2 aperture event references unknown aperture index {aperture_index}"
                    ))
                })?;
                if aperture.policy != policy {
                    return Err(PyValueError::new_err(format!(
                        "native transport v2 aperture event policy disagrees with canonical descriptor `{}`",
                        aperture.name
                    )));
                }
                let outcome_name = match outcome {
                    NativeTransportApertureOutcomeV2::Transmitted => "transmitted",
                    NativeTransportApertureOutcomeV2::Blocked => "blocked",
                };
                item.set_item("kind", "aperture_intersection")?;
                item.set_item("component_name", &aperture.name)?;
                item.set_item("aperture_index", aperture_index)?;
                item.set_item(
                    "local_position_m",
                    native_transport_v2_local_position(
                        event.position_m,
                        aperture.origin_m,
                        aperture.u_axis,
                        aperture.v_axis,
                        aperture.normal,
                    ),
                )?;
                item.set_item(
                    "crossing_direction",
                    native_transport_v2_direction_name(direction),
                )?;
                item.set_item("outcome", outcome_name)?;
                item.set_item(
                    "selected_aperture_policy",
                    native_transport_v2_policy_name(policy),
                )?;
                item.set_item(
                    "policy",
                    if outcome == NativeTransportApertureOutcomeV2::Transmitted {
                        "transmit"
                    } else {
                        native_transport_v2_policy_name(policy)
                    },
                )?;
            }
            NativeTransportEventKindV2::DomainExit {
                domain_index,
                policy,
            } => {
                let domain = tracking_domains.get(domain_index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "native transport v2 domain-exit event references unknown domain index {domain_index}"
                    ))
                })?;
                if domain.policy != policy {
                    return Err(PyValueError::new_err(format!(
                        "native transport v2 domain-exit event policy disagrees with canonical descriptor `{}`",
                        domain.name
                    )));
                }
                item.set_item("kind", "domain_exit")?;
                item.set_item("component_name", &domain.name)?;
                item.set_item("domain_index", domain_index)?;
                item.set_item(
                    "domain_type",
                    native_transport_v2_domain_shape_name(domain.shape),
                )?;
                item.set_item(
                    "boundary_policy",
                    native_transport_v2_domain_policy_name(policy),
                )?;
                item.set_item("policy", native_transport_v2_domain_policy_name(policy))?;
            }
            NativeTransportEventKindV2::TimeLimit => {
                item.set_item("kind", "time_limit")?;
            }
        }
        match event.localization {
            NativeTransportEventLocalizationV2::InitialStateOwnership => {
                item.set_item("localization", "initial_state_ownership")?;
                item.set_item("contact_kind", "initial_state_ownership")?;
                item.set_item("causal_epoch", 0_u64)?;
            }
            NativeTransportEventLocalizationV2::AcceptedStepChord {
                step_index,
                fraction,
            } => {
                let causal_epoch = step_index.checked_add(1).ok_or_else(|| {
                    PyValueError::new_err(
                        "native transport v2 accepted-step event causal epoch overflowed u64",
                    )
                })?;
                item.set_item("localization", "accepted_step_chord")?;
                let contact_kind = match event.kind {
                    NativeTransportEventKindV2::DomainExit { .. } if fraction == 0.0 => {
                        "boundary_departure"
                    }
                    NativeTransportEventKindV2::DomainExit { .. } => "boundary_crossing",
                    _ => "plane_crossing",
                };
                item.set_item("contact_kind", contact_kind)?;
                item.set_item("step_index", step_index)?;
                item.set_item("step_fraction", fraction)?;
                item.set_item("causal_epoch", causal_epoch)?;
            }
            NativeTransportEventLocalizationV2::FixedTimeLimit { completed_steps } => {
                item.set_item("localization", "fixed_time_limit")?;
                item.set_item("completed_steps", completed_steps)?;
                item.set_item("causal_epoch", completed_steps)?;
            }
        }
        item.set_item("time_s", event.time_s)?;
        item.set_item(
            "position_m",
            (
                event.position_m[0],
                event.position_m[1],
                event.position_m[2],
            ),
        )?;
        item.set_item(
            "momentum_kg_m_s",
            (
                event.momentum_kg_m_s[0],
                event.momentum_kg_m_s[1],
                event.momentum_kg_m_s[2],
            ),
        )?;
        result.append(item)?;
    }
    Ok(result)
}

fn native_transport_v2_event_counts(events: &[NativeTransportEventV2]) -> [usize; 5] {
    let mut counts = [0_usize; 5];
    for event in events {
        match event.kind {
            NativeTransportEventKindV2::ObservationPlane { .. } => counts[0] += 1,
            NativeTransportEventKindV2::Aperture {
                outcome: NativeTransportApertureOutcomeV2::Transmitted,
                ..
            } => counts[1] += 1,
            NativeTransportEventKindV2::Aperture {
                outcome: NativeTransportApertureOutcomeV2::Blocked,
                ..
            } => counts[2] += 1,
            NativeTransportEventKindV2::DomainExit { .. } => counts[3] += 1,
            NativeTransportEventKindV2::TimeLimit => counts[4] += 1,
        }
    }
    counts
}

#[allow(clippy::too_many_arguments)]
fn native_transport_v2_info_to_python<'py>(
    py: Python<'py>,
    attestation: &PreparedV2Attestation,
    info: NativeTransportSessionV2Info,
    state: NativeTransportSessionV2State,
    events: &[NativeTransportEventV2],
    precision_defaulted: bool,
    observation_plane_count: usize,
    aperture_count: usize,
    tracking_domains: &[NativeTransportTrackingDomainV2],
) -> PyResult<Bound<'py, PyDict>> {
    let counts = native_transport_v2_event_counts(events);
    let mut domain_shape_counts = [0_usize; 2];
    let mut domain_policy_counts = [0_usize; 2];
    for domain in tracking_domains {
        match domain.shape {
            NativeTransportTrackingDomainShapeV2::AxisAlignedBox { .. } => {
                domain_shape_counts[0] += 1
            }
            NativeTransportTrackingDomainShapeV2::Cylinder { .. } => domain_shape_counts[1] += 1,
        }
        match domain.policy {
            NativeTransportTrackingDomainPolicyV2::Terminate => domain_policy_counts[0] += 1,
            NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove => {
                domain_policy_counts[1] += 1
            }
        }
    }
    let (
        backend_used,
        backend_scope,
        cuda_implemented,
        device_index,
        terminal_particle_state_download_only,
        active_particle_state_exposure,
        event_transfer_mode,
        status_transfer_mode,
    ) = match info.backend {
        NativeTransportSessionBackend::Cpu => (
            "cpu",
            "cpu_reference_geometry",
            cfg!(feature = "cuda"),
            None,
            false,
            "host_current_state",
            "host_no_device_transfer",
            "host_no_device_transfer",
        ),
        NativeTransportSessionBackend::Cuda { device_index } => (
            "cuda",
            "cuda_tagged_combined_geometry",
            true,
            Some(device_index),
            true,
            "none_device_resident_until_terminal",
            "incremental_device_queue_tail",
            "event_derived_deltas_terminal_snapshot",
        ),
    };
    let metadata = PyDict::new_bound(py);
    metadata.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V2_VERSION)?;
    metadata.set_item("descriptor_version", &attestation.descriptor_version)?;
    metadata.set_item("payload_sha256", &attestation.payload_sha256)?;
    metadata.set_item("descriptor_digest_verified", true)?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_V2_ABI_VERSION)?;
    metadata.set_item("backend_requested", &attestation.backend_requested)?;
    metadata.set_item("backend_used", backend_used)?;
    metadata.set_item("backend_scope", backend_scope)?;
    metadata.set_item("cuda_implemented", cuda_implemented)?;
    metadata.set_item("device_index", device_index)?;
    metadata.set_item("backend_fallback", false)?;
    metadata.set_item("precision_fallback", false)?;
    metadata.set_item("precision", info.precision.as_str())?;
    metadata.set_item("state_precision", info.precision.state_precision())?;
    metadata.set_item("field_precision", info.precision.field_precision())?;
    metadata.set_item("precision_defaulted", precision_defaulted)?;
    metadata.set_item(
        "precision_default_policy",
        "omitted precision selects float64 on CPU and float32 on CUDA; unsupported values fail",
    )?;
    metadata.set_item("integrator", info.integrator.as_str())?;
    metadata.set_item("state", native_transport_v2_state_name(state))?;
    metadata.set_item("particle_count", info.particle_count)?;
    metadata.set_item("active_particle_count", info.active_particle_count)?;
    metadata.set_item(
        "aperture_absorbed_particle_count",
        info.aperture_absorbed_particle_count,
    )?;
    metadata.set_item(
        "domain_exit_particle_count",
        info.domain_exit_particle_count,
    )?;
    metadata.set_item("time_limit_particle_count", info.time_limit_particle_count)?;
    metadata.set_item("resident_state_bytes", info.resident_state_bytes)?;
    metadata.set_item("state_upload_count", info.state_upload_count)?;
    metadata.set_item("state_download_count", info.state_download_count)?;
    metadata.set_item("resident_geometry_bytes", info.resident_geometry_bytes)?;
    metadata.set_item("resident_aperture_bytes", info.resident_aperture_bytes)?;
    metadata.set_item("descriptor_upload_count", info.descriptor_upload_count)?;
    metadata.set_item("event_download_count", info.event_download_count)?;
    metadata.set_item(
        "event_record_download_count",
        info.event_record_download_count,
    )?;
    metadata.set_item("event_download_bytes", info.event_download_bytes)?;
    metadata.set_item("event_transfer_mode", event_transfer_mode)?;
    metadata.set_item("status_download_count", info.status_download_count)?;
    metadata.set_item(
        "status_record_download_count",
        info.status_record_download_count,
    )?;
    metadata.set_item("status_download_bytes", info.status_download_bytes)?;
    metadata.set_item("status_transfer_mode", status_transfer_mode)?;
    metadata.set_item(
        "resident_conservation_bytes",
        info.resident_conservation_bytes,
    )?;
    metadata.set_item(
        "conservation_download_count",
        info.conservation_download_count,
    )?;
    metadata.set_item("conservation_applicable", info.conservation_applicable)?;
    metadata.set_item("conservation_available", info.conservation_available)?;
    metadata.set_item(
        "conservation_scope",
        "per_particle_maximum_relative_kinetic_energy_drift_over_every_committed_accepted_state",
    )?;
    metadata.set_item("conservation_exposure", "terminal_only")?;
    metadata.set_item("advance_call_count", info.advance_call_count)?;
    metadata.set_item("advanced_steps", info.advanced_steps)?;
    metadata.set_item(
        "failure_kind",
        info.failure_kind.map(native_transport_v2_failure_name),
    )?;
    metadata.set_item("event_overflow_count", info.event_overflow_count)?;
    metadata.set_item("event_capacity", info.event_capacity)?;
    metadata.set_item("event_count", info.event_count)?;
    metadata.set_item("observation_plane_event_count", counts[0])?;
    metadata.set_item("aperture_transmitted_event_count", counts[1])?;
    metadata.set_item("aperture_blocked_event_count", counts[2])?;
    metadata.set_item("domain_exit_event_count", counts[3])?;
    metadata.set_item("time_limit_event_count", counts[4])?;
    metadata.set_item("observation_plane_count", observation_plane_count)?;
    metadata.set_item("aperture_count", aperture_count)?;
    metadata.set_item("tracking_domain_count", tracking_domains.len())?;
    metadata.set_item("tracking_domain_composition", "intersection_all_closed")?;
    metadata.set_item("tracking_domain_boundaries", "closed")?;
    metadata.set_item("tracking_domain_shapes", ["axis_aligned_box", "cylinder"])?;
    metadata.set_item(
        "tracking_domain_policies",
        ["terminate", "record_exit_and_remove"],
    )?;
    let shape_counts = PyDict::new_bound(py);
    shape_counts.set_item("axis_aligned_box", domain_shape_counts[0])?;
    shape_counts.set_item("cylinder", domain_shape_counts[1])?;
    metadata.set_item("tracking_domain_shape_counts", shape_counts)?;
    let policy_counts = PyDict::new_bound(py);
    policy_counts.set_item("terminate", domain_policy_counts[0])?;
    policy_counts.set_item("record_exit_and_remove", domain_policy_counts[1])?;
    metadata.set_item("tracking_domain_policy_counts", policy_counts)?;
    metadata.set_item("cross_call_program_residency", true)?;
    metadata.set_item("cross_call_particle_state_residency", true)?;
    metadata.set_item("native_event_orchestration", true)?;
    metadata.set_item("particle_indices_preserved", true)?;
    metadata.set_item("blocked_particle_state_frozen", true)?;
    metadata.set_item("early_completion_when_all_absorbed", true)?;
    metadata.set_item("terminal_particle_state_frozen", true)?;
    metadata.set_item("early_completion_when_all_terminal", true)?;
    metadata.set_item(
        "terminal_particle_state_download_only",
        terminal_particle_state_download_only,
    )?;
    metadata.set_item(
        "active_particle_state_exposure",
        active_particle_state_exposure,
    )?;
    metadata.set_item("cuda_combined_observation_planes", cfg!(feature = "cuda"))?;
    metadata.set_item("cuda_tracking_domains", cfg!(feature = "cuda"))?;
    metadata.set_item(
        "event_kinds",
        [
            "observation_plane_hit",
            "aperture_intersection",
            "domain_exit",
            "time_limit",
        ],
    )?;
    metadata.set_item("event_delivery", "cumulative_events_plus_new_events_delta")?;
    metadata.set_item(
        "python_result_container_reuse",
        "exact_shared_state_and_full_history_delta_aliases",
    )?;
    metadata.set_item("python_new_events_alias_when_full_history", true)?;
    metadata.set_item(
        "event_order",
        "time_then_causal_epoch_then_observation_then_transmitted_aperture_then_blocked_aperture_then_domain_exit_then_time_limit_then_particle_index_then_canonical_component_name",
    )?;
    let causal_epoch_order = PyDict::new_bound(py);
    causal_epoch_order.set_item("initial_state_ownership", 0)?;
    causal_epoch_order.set_item("accepted_step_chord", "step_index_plus_one")?;
    causal_epoch_order.set_item("fixed_time_limit", "completed_steps")?;
    metadata.set_item("causal_epoch_order", causal_epoch_order)?;
    metadata.set_item(
        "localization_contract",
        NATIVE_TRANSPORT_SESSION_V2_LOCALIZATION_CONTRACT,
    )?;
    metadata.set_item(
        "localization_limitation",
        "accepted endpoint chords can miss grazing and same-side recrossings; blocked state uses chord interpolation without fractional pusher replay",
    )?;
    let tracking_domain_localization = PyDict::new_bound(py);
    tracking_domain_localization.set_item("membership", "closed")?;
    tracking_domain_localization.set_item(
        "accepted_chord_eligibility",
        "closed_inside_start_to_exterior_endpoint",
    )?;
    tracking_domain_localization.set_item(
        "method",
        "analytic_aabb_slab_or_finite_cylinder_cap_and_radial_chord",
    )?;
    tracking_domain_localization.set_item("boundary_departure_step_fraction", 0.0)?;
    tracking_domain_localization.set_item(
        "limitation",
        "accepted endpoint chords can miss same-side curved-path exit and re-entry",
    )?;
    metadata.set_item("tracking_domain_localization", tracking_domain_localization)?;
    metadata.set_item("opening_boundaries", "closed_transmitted")?;
    metadata.set_item("opcode_order", &attestation.opcode_order)?;
    metadata.set_item("source_field_names", &attestation.source_field_names)?;
    metadata.set_item("uniform_field_count", attestation.typed_counts[0])?;
    metadata.set_item("glaser_field_count", attestation.typed_counts[1])?;
    metadata.set_item(
        "parallel_plate_gap_field_count",
        attestation.typed_counts[2],
    )?;
    metadata.set_item(
        "magnetic_multipole_field_count",
        attestation.typed_counts[3],
    )?;
    metadata.set_item(
        "nonclaims",
        [
            "no_finite_thickness_apertures",
            "no_scattering_or_diffraction",
            "no_adaptive_stepping",
            "no_unconditional_continuous_collision_detection",
            "no_trajectory_retention",
            "no_multi_gpu_scheduling",
            "no_checkpoint_or_restart",
        ],
    )?;
    Ok(metadata)
}

#[allow(clippy::too_many_arguments)]
fn native_transport_v3_info_to_python<'py>(
    py: Python<'py>,
    attestation: &PreparedV3Attestation,
    info: NativeTransportSessionV3Info,
    state: NativeTransportSessionV2State,
    events: &[NativeTransportEventV2],
    precision_defaulted: bool,
    observation_plane_count: usize,
    aperture_count: usize,
    tracking_domains: &[NativeTransportTrackingDomainV2],
) -> PyResult<Bound<'py, PyDict>> {
    let compatibility_attestation = PreparedV2Attestation {
        descriptor_version: attestation.descriptor_version.clone(),
        payload_sha256: attestation.source_content_sha256.clone(),
        opcode_order: attestation.opcode_order.clone(),
        source_field_names: attestation.source_field_names.clone(),
        typed_counts: [
            attestation.typed_counts[0],
            attestation.typed_counts[1],
            attestation.typed_counts[2],
            attestation.typed_counts[3],
        ],
        backend_requested: attestation.backend_requested.clone(),
        precision: attestation.precision,
        integrator: attestation.integrator,
        device_index: attestation.device_index,
    };
    let metadata = native_transport_v2_info_to_python(
        py,
        &compatibility_attestation,
        info.base,
        state,
        events,
        precision_defaulted,
        observation_plane_count,
        aperture_count,
        tracking_domains,
    )?;
    metadata.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V3_VERSION)?;
    metadata.set_item("descriptor_version", &attestation.descriptor_version)?;
    metadata.del_item("payload_sha256")?;
    metadata.set_item("source_content_sha256", &attestation.source_content_sha256)?;
    metadata.set_item("source_content_digest_verified", true)?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_V3_ABI_VERSION)?;
    metadata.set_item("rectilinear_map_count", attestation.typed_counts[4])?;
    metadata.set_item("map_count", info.map_count)?;
    metadata.set_item(
        "resident_map_descriptor_bytes",
        info.resident_map_descriptor_bytes,
    )?;
    metadata.set_item("resident_map_axis_bytes", info.resident_map_axis_bytes)?;
    metadata.set_item("resident_map_field_bytes", info.resident_map_field_bytes)?;
    metadata.set_item("resident_map_bytes", info.resident_map_bytes)?;
    metadata.set_item("map_upload_count", info.map_upload_count)?;
    metadata.set_item("map_source_sha256", &attestation.map_source_sha256)?;
    metadata.set_item("map_encoded_sha256", &attestation.map_encoded_sha256)?;
    metadata.set_item("map_out_of_bounds_policies", ["error", "zero", "clamp"])?;
    metadata.set_item(
        "map_layout",
        "rectilinear_c_order_z_fastest_component_major",
    )?;
    Ok(metadata)
}

fn native_transport_v2_set_particle_state(
    py: Python<'_>,
    result: &Bound<'_, PyDict>,
    particles: Option<&ParticleBatch>,
    statuses: &[NativeTransportParticleStatusV2],
    completed: bool,
) -> PyResult<()> {
    let status_names = PyList::empty_bound(py);
    for status in statuses {
        status_names.append(native_transport_v2_status_name(*status))?;
    }
    result.set_item("particle_statuses", &status_names)?;
    if let Some(particles) = particles {
        let positions = PyList::empty_bound(py);
        let momenta = PyList::empty_bound(py);
        for index in 0..particles.len() {
            positions.append((particles.x[index], particles.y[index], particles.z[index]))?;
            momenta.append((
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ))?;
        }
        result.set_item("positions", &positions)?;
        result.set_item("momenta", &momenta)?;
        let current_state = PyDict::new_bound(py);
        current_state.set_item("positions", &positions)?;
        current_state.set_item("momenta", &momenta)?;
        current_state.set_item("particle_statuses", &status_names)?;
        result.set_item("current_state", &current_state)?;
        if completed {
            result.set_item("final_state", current_state)?;
        } else {
            result.set_item("final_state", None::<PyObject>)?;
        }
    } else {
        result.set_item("positions", None::<PyObject>)?;
        result.set_item("momenta", None::<PyObject>)?;
        result.set_item("current_state", None::<PyObject>)?;
        result.set_item("final_state", None::<PyObject>)?;
    }
    Ok(())
}

fn native_transport_v2_set_conservation(
    result: &Bound<'_, PyDict>,
    maximum_relative_drift: Option<&[f64]>,
) -> PyResult<()> {
    result.set_item(
        "maximum_relative_kinetic_energy_drift_by_particle",
        maximum_relative_drift,
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    program,
    descriptor_version,
    payload_sha256,
    positions,
    momenta,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    event_capacity,
    backend = "cpu",
    precision = None,
    device_index = 0,
    integrator = "boris",
    observation_planes = None,
    apertures = None,
    tracking_domains = None
))]
fn create_native_transport_session_v2(
    py: Python<'_>,
    program: &Bound<'_, PyDict>,
    descriptor_version: &str,
    payload_sha256: &str,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    event_capacity: usize,
    backend: &str,
    precision: Option<&str>,
    device_index: usize,
    integrator: &str,
    observation_planes: Option<&Bound<'_, PyList>>,
    apertures: Option<&Bound<'_, PyList>>,
    tracking_domains: Option<&Bound<'_, PyList>>,
) -> PyResult<PyObject> {
    let ParsedStaticFieldProgramV2 {
        program,
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        uniform_count,
        glaser_count,
        gap_count,
        multipole_count,
    } = parse_static_field_program_v2(py, program)?;
    if descriptor_version != parsed_descriptor_version {
        return Err(PyValueError::new_err(format!(
            "explicit descriptor_version `{descriptor_version}` does not match program descriptor `{parsed_descriptor_version}`"
        )));
    }
    if payload_sha256 != parsed_payload_sha256 {
        return Err(PyValueError::new_err(format!(
            "explicit payload_sha256 `{payload_sha256}` does not match verified program digest `{parsed_payload_sha256}`"
        )));
    }
    let backend_requested = backend.to_ascii_lowercase();
    let selected_backend = match backend_requested.as_str() {
        "cpu" => {
            if device_index != 0 {
                return Err(PyValueError::new_err(
                    "native transport session v2 CPU backend requires device_index=0",
                ));
            }
            NativeTransportSessionBackend::Cpu
        }
        "cuda" | "gpu" => NativeTransportSessionBackend::Cuda { device_index },
        "auto" => {
            return Err(PyValueError::new_err(
                "native transport session v2 requires an explicit CPU or CUDA backend; auto selection is unsupported",
            ))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown native transport session v2 backend `{backend}`; expected cpu, cuda, or gpu"
            )))
        }
    };
    if event_capacity == 0 {
        return Err(PyValueError::new_err(
            "native transport session v2 requires a positive total event_capacity",
        ));
    }
    let precision_defaulted = precision.is_none();
    let precision = match precision {
        Some(value) => value.parse::<Precision>().map_err(to_python_error)?,
        None => match selected_backend {
            NativeTransportSessionBackend::Cpu => Precision::Float64,
            NativeTransportSessionBackend::Cuda { .. } => Precision::Float32,
        },
    };
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let observation_planes =
        parse_native_transport_observation_planes_v2(observation_planes, event_capacity)?;
    let apertures = parse_native_transport_apertures_v2(apertures)?;
    let tracking_domains = parse_native_transport_tracking_domains_v2(tracking_domains)?;
    let mut geometry_names =
        HashSet::with_capacity(observation_planes.len() + apertures.len() + tracking_domains.len());
    for name in observation_planes
        .iter()
        .map(|plane| plane.name.as_str())
        .chain(apertures.iter().map(|aperture| aperture.name.as_str()))
        .chain(tracking_domains.iter().map(|domain| domain.name.as_str()))
    {
        if !geometry_names.insert(name) {
            return Err(PyValueError::new_err(format!(
                "native transport session v2 geometry name `{name}` is duplicated"
            )));
        }
    }
    let positions = positions
        .into_iter()
        .map(|(x, y, z)| [x, y, z])
        .collect::<Vec<_>>();
    let momenta = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect::<Vec<_>>();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };
    let runtime = py
        .allow_threads(move || {
            NativeTransportSessionV2::new(NativeTransportSessionV2Descriptor {
                program,
                backend: selected_backend,
                precision,
                integrator,
                particles,
                config,
                observation_planes,
                apertures,
                tracking_domains,
                event_capacity,
            })
        })
        .map_err(to_python_error)?;
    let observation_plane_frames = runtime.observation_planes().to_vec();
    let aperture_frames = runtime.apertures().to_vec();
    let tracking_domain_frames = runtime.tracking_domains().to_vec();
    let info = runtime.info().map_err(to_python_error)?;
    let state = runtime.state();
    let initial_events = runtime.events().to_vec();
    let current_particles = match info.backend {
        NativeTransportSessionBackend::Cpu => Some(runtime.particles().map_err(to_python_error)?),
        NativeTransportSessionBackend::Cuda { .. }
            if state == NativeTransportSessionV2State::Completed =>
        {
            Some(runtime.particles().map_err(to_python_error)?)
        }
        NativeTransportSessionBackend::Cuda { .. } => None,
    };
    let current_statuses = runtime.particle_statuses().to_vec();
    let current_conservation = runtime
        .maximum_relative_kinetic_energy_drift_by_particle()
        .map(<[f64]>::to_vec);
    let attestation = PreparedV2Attestation {
        descriptor_version: parsed_descriptor_version,
        payload_sha256: parsed_payload_sha256,
        opcode_order,
        source_field_names,
        typed_counts: [uniform_count, glaser_count, gap_count, multipole_count],
        backend_requested,
        precision,
        integrator,
        device_index,
    };
    let metadata = native_transport_v2_info_to_python(
        py,
        &attestation,
        info,
        state,
        &initial_events,
        precision_defaulted,
        observation_plane_frames.len(),
        aperture_frames.len(),
        &tracking_domain_frames,
    )?;
    let handle = Py::new(
        py,
        PyNativeTransportSessionV2 {
            inner: Arc::new(Mutex::new(runtime)),
            attestation,
            precision_defaulted,
            observation_planes: observation_plane_frames.clone(),
            apertures: aperture_frames.clone(),
            tracking_domains: tracking_domain_frames.clone(),
            event_capacity,
        },
    )?;
    let result = PyDict::new_bound(py);
    result.set_item("handle", handle)?;
    result.set_item("metadata", metadata)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    let initial_events_py = native_transport_v2_events_to_python(
        py,
        &initial_events,
        &observation_plane_frames,
        &aperture_frames,
        &tracking_domain_frames,
    )?;
    result.set_item("events", &initial_events_py)?;
    result.set_item("new_events", &initial_events_py)?;
    native_transport_v2_set_particle_state(
        py,
        &result,
        current_particles.as_ref(),
        &current_statuses,
        state == NativeTransportSessionV2State::Completed,
    )?;
    native_transport_v2_set_conservation(&result, current_conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    program,
    descriptor_version,
    source_content_sha256,
    positions,
    momenta,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    event_capacity,
    backend = "cpu",
    precision = None,
    device_index = 0,
    integrator = "boris",
    observation_planes = None,
    apertures = None,
    tracking_domains = None
))]
fn create_native_transport_session_v3(
    py: Python<'_>,
    program: &Bound<'_, PyDict>,
    descriptor_version: &str,
    source_content_sha256: &str,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    event_capacity: usize,
    backend: &str,
    precision: Option<&str>,
    device_index: usize,
    integrator: &str,
    observation_planes: Option<&Bound<'_, PyList>>,
    apertures: Option<&Bound<'_, PyList>>,
    tracking_domains: Option<&Bound<'_, PyList>>,
) -> PyResult<PyObject> {
    let ParsedStaticFieldProgramV3 {
        program,
        descriptor_version: parsed_descriptor_version,
        source_content_sha256: parsed_source_content_sha256,
        opcode_order,
        source_field_names,
        typed_counts,
        map_source_sha256,
    } = parse_static_field_program_v3(py, program)?;
    if descriptor_version != parsed_descriptor_version {
        return Err(PyValueError::new_err(format!(
            "explicit descriptor_version `{descriptor_version}` does not match program descriptor `{parsed_descriptor_version}`"
        )));
    }
    if source_content_sha256 != parsed_source_content_sha256 {
        return Err(PyValueError::new_err(format!(
            "explicit source_content_sha256 `{source_content_sha256}` does not match verified program digest `{parsed_source_content_sha256}`"
        )));
    }
    let backend_requested = backend.to_ascii_lowercase();
    let selected_backend = match backend_requested.as_str() {
        "cpu" => {
            if device_index != 0 {
                return Err(PyValueError::new_err(
                    "native transport session v3 CPU backend requires device_index=0",
                ));
            }
            NativeTransportSessionBackend::Cpu
        }
        "cuda" | "gpu" => NativeTransportSessionBackend::Cuda { device_index },
        "auto" => {
            return Err(PyValueError::new_err(
                "native transport session v3 requires an explicit CPU or CUDA backend; auto selection is unsupported",
            ))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown native transport session v3 backend `{backend}`; expected cpu, cuda, or gpu"
            )))
        }
    };
    if event_capacity == 0 {
        return Err(PyValueError::new_err(
            "native transport session v3 requires a positive total event_capacity",
        ));
    }
    let precision_defaulted = precision.is_none();
    let precision = match precision {
        Some(value) => value.parse::<Precision>().map_err(to_python_error)?,
        None => match selected_backend {
            NativeTransportSessionBackend::Cpu => Precision::Float64,
            NativeTransportSessionBackend::Cuda { .. } => Precision::Float32,
        },
    };
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let map_encoded_sha256 = program
        .terms
        .iter()
        .filter_map(|term| match term {
            StaticFieldTermV3::RectilinearMap(map) => {
                Some(rectilinear_map_encoded_sha256(map, precision).map_err(to_python_error))
            }
            StaticFieldTermV3::Analytical(_) => None,
        })
        .collect::<PyResult<Vec<_>>>()?;
    let observation_planes =
        parse_native_transport_observation_planes_v2(observation_planes, event_capacity)?;
    let apertures = parse_native_transport_apertures_v2(apertures)?;
    let tracking_domains = parse_native_transport_tracking_domains_v2(tracking_domains)?;
    let mut geometry_names =
        HashSet::with_capacity(observation_planes.len() + apertures.len() + tracking_domains.len());
    for name in observation_planes
        .iter()
        .map(|plane| plane.name.as_str())
        .chain(apertures.iter().map(|aperture| aperture.name.as_str()))
        .chain(tracking_domains.iter().map(|domain| domain.name.as_str()))
    {
        if !geometry_names.insert(name) {
            return Err(PyValueError::new_err(format!(
                "native transport session v3 geometry name `{name}` is duplicated"
            )));
        }
    }
    let positions = positions
        .into_iter()
        .map(|(x, y, z)| [x, y, z])
        .collect::<Vec<_>>();
    let momenta = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect::<Vec<_>>();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };
    let runtime = py
        .allow_threads(move || {
            NativeTransportSessionV3::new(NativeTransportSessionV3Descriptor {
                program,
                backend: selected_backend,
                precision,
                integrator,
                particles,
                config,
                observation_planes,
                apertures,
                tracking_domains,
                event_capacity,
            })
        })
        .map_err(to_python_error)?;
    let observation_plane_frames = runtime.observation_planes().to_vec();
    let aperture_frames = runtime.apertures().to_vec();
    let tracking_domain_frames = runtime.tracking_domains().to_vec();
    let info = runtime.info().map_err(to_python_error)?;
    let state = runtime.state();
    let initial_events = runtime.events().to_vec();
    let current_particles = match info.base.backend {
        NativeTransportSessionBackend::Cpu => Some(runtime.particles().map_err(to_python_error)?),
        NativeTransportSessionBackend::Cuda { .. }
            if state == NativeTransportSessionV2State::Completed =>
        {
            Some(runtime.particles().map_err(to_python_error)?)
        }
        NativeTransportSessionBackend::Cuda { .. } => None,
    };
    let current_statuses = runtime.particle_statuses().to_vec();
    let current_conservation = runtime
        .maximum_relative_kinetic_energy_drift_by_particle()
        .map(<[f64]>::to_vec);
    let attestation = PreparedV3Attestation {
        descriptor_version: parsed_descriptor_version,
        source_content_sha256: parsed_source_content_sha256,
        opcode_order,
        source_field_names,
        typed_counts,
        map_source_sha256,
        map_encoded_sha256,
        backend_requested,
        precision,
        integrator,
        device_index,
    };
    let metadata = native_transport_v3_info_to_python(
        py,
        &attestation,
        info,
        state,
        &initial_events,
        precision_defaulted,
        observation_plane_frames.len(),
        aperture_frames.len(),
        &tracking_domain_frames,
    )?;
    let handle = Py::new(
        py,
        PyNativeTransportSessionV3 {
            inner: Arc::new(Mutex::new(runtime)),
            attestation,
            precision_defaulted,
            observation_planes: observation_plane_frames.clone(),
            apertures: aperture_frames.clone(),
            tracking_domains: tracking_domain_frames.clone(),
            event_capacity,
        },
    )?;
    let result = PyDict::new_bound(py);
    result.set_item("handle", handle)?;
    result.set_item("metadata", metadata)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    let initial_events_py = native_transport_v2_events_to_python(
        py,
        &initial_events,
        &observation_plane_frames,
        &aperture_frames,
        &tracking_domain_frames,
    )?;
    result.set_item("events", &initial_events_py)?;
    result.set_item("new_events", &initial_events_py)?;
    native_transport_v2_set_particle_state(
        py,
        &result,
        current_particles.as_ref(),
        &current_statuses,
        state == NativeTransportSessionV2State::Completed,
    )?;
    native_transport_v2_set_conservation(&result, current_conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle, steps))]
fn advance_native_transport_session_v2(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV2>,
    steps: u64,
) -> PyResult<PyObject> {
    let (
        inner,
        attestation,
        precision_defaulted,
        observation_planes,
        apertures,
        tracking_domains,
        event_capacity,
    ) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.clone(),
            handle_ref.apertures.clone(),
            handle_ref.tracking_domains.clone(),
            handle_ref.event_capacity,
        )
    };
    let (advance, state, info, particles, statuses, events, new_event_start, conservation) = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v2 mutex was poisoned".to_owned(),
                )
            })?;
            let event_count_before = runtime.events().len();
            let advance = runtime.advance(steps)?;
            let state = runtime.state();
            let info = runtime.info()?;
            let particles = match info.backend {
                NativeTransportSessionBackend::Cpu => Some(runtime.particles()?),
                NativeTransportSessionBackend::Cuda { .. } if advance.completed => {
                    Some(runtime.particles()?)
                }
                NativeTransportSessionBackend::Cuda { .. } => None,
            };
            let statuses = runtime.particle_statuses().to_vec();
            let events = runtime.events().to_vec();
            let conservation = runtime
                .maximum_relative_kinetic_energy_drift_by_particle()
                .map(<[f64]>::to_vec);
            Ok::<_, SimulationError>((
                advance,
                state,
                info,
                particles,
                statuses,
                events,
                event_count_before,
                conservation,
            ))
        })
        .map_err(to_python_error)?;
    if event_capacity != info.event_capacity {
        return Err(PyRuntimeError::new_err(
            "native transport session v2 handle event capacity disagrees with resident info",
        ));
    }
    let result = PyDict::new_bound(py);
    result.set_item("requested_steps", advance.requested_steps)?;
    result.set_item("advanced_steps", advance.advanced_steps)?;
    result.set_item("events_added", advance.events_added)?;
    result.set_item("active_particle_count", advance.active_particle_count)?;
    result.set_item("completed", advance.completed)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item(
        "metadata",
        native_transport_v2_info_to_python(
            py,
            &attestation,
            info,
            state,
            &events,
            precision_defaulted,
            observation_planes.len(),
            apertures.len(),
            &tracking_domains,
        )?,
    )?;
    let events_py = native_transport_v2_events_to_python(
        py,
        &events,
        &observation_planes,
        &apertures,
        &tracking_domains,
    )?;
    result.set_item("events", &events_py)?;
    if new_event_start == 0 {
        result.set_item("new_events", &events_py)?;
    } else {
        let new_events = events.get(new_event_start..).ok_or_else(|| {
            PyRuntimeError::new_err(
                "native transport session v2 new-event offset exceeds cumulative history",
            )
        })?;
        result.set_item(
            "new_events",
            native_transport_v2_events_to_python(
                py,
                new_events,
                &observation_planes,
                &apertures,
                &tracking_domains,
            )?,
        )?;
    }
    native_transport_v2_set_particle_state(
        py,
        &result,
        particles.as_ref(),
        &statuses,
        advance.completed,
    )?;
    native_transport_v2_set_conservation(&result, conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle, steps))]
fn advance_native_transport_session_v3(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV3>,
    steps: u64,
) -> PyResult<PyObject> {
    let (
        inner,
        attestation,
        precision_defaulted,
        observation_planes,
        apertures,
        tracking_domains,
        event_capacity,
    ) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.clone(),
            handle_ref.apertures.clone(),
            handle_ref.tracking_domains.clone(),
            handle_ref.event_capacity,
        )
    };
    let (advance, state, info, particles, statuses, events, new_event_start, conservation) = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v3 mutex was poisoned".to_owned(),
                )
            })?;
            let event_count_before = runtime.events().len();
            let advance = runtime.advance(steps)?;
            let state = runtime.state();
            let info = runtime.info()?;
            let particles = match info.base.backend {
                NativeTransportSessionBackend::Cpu => Some(runtime.particles()?),
                NativeTransportSessionBackend::Cuda { .. } if advance.completed => {
                    Some(runtime.particles()?)
                }
                NativeTransportSessionBackend::Cuda { .. } => None,
            };
            let statuses = runtime.particle_statuses().to_vec();
            let events = runtime.events().to_vec();
            let conservation = runtime
                .maximum_relative_kinetic_energy_drift_by_particle()
                .map(<[f64]>::to_vec);
            Ok::<_, SimulationError>((
                advance,
                state,
                info,
                particles,
                statuses,
                events,
                event_count_before,
                conservation,
            ))
        })
        .map_err(to_python_error)?;
    if event_capacity != info.base.event_capacity {
        return Err(PyRuntimeError::new_err(
            "native transport session v3 handle event capacity disagrees with resident info",
        ));
    }
    let result = PyDict::new_bound(py);
    result.set_item("requested_steps", advance.requested_steps)?;
    result.set_item("advanced_steps", advance.advanced_steps)?;
    result.set_item("events_added", advance.events_added)?;
    result.set_item("active_particle_count", advance.active_particle_count)?;
    result.set_item("completed", advance.completed)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item(
        "metadata",
        native_transport_v3_info_to_python(
            py,
            &attestation,
            info,
            state,
            &events,
            precision_defaulted,
            observation_planes.len(),
            apertures.len(),
            &tracking_domains,
        )?,
    )?;
    let events_py = native_transport_v2_events_to_python(
        py,
        &events,
        &observation_planes,
        &apertures,
        &tracking_domains,
    )?;
    result.set_item("events", &events_py)?;
    if new_event_start == 0 {
        result.set_item("new_events", &events_py)?;
    } else {
        let new_events = events.get(new_event_start..).ok_or_else(|| {
            PyRuntimeError::new_err(
                "native transport session v3 new-event offset exceeds cumulative history",
            )
        })?;
        result.set_item(
            "new_events",
            native_transport_v2_events_to_python(
                py,
                new_events,
                &observation_planes,
                &apertures,
                &tracking_domains,
            )?,
        )?;
    }
    native_transport_v2_set_particle_state(
        py,
        &result,
        particles.as_ref(),
        &statuses,
        advance.completed,
    )?;
    native_transport_v2_set_conservation(&result, conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn native_transport_session_v2_info(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV2>,
) -> PyResult<PyObject> {
    let (
        inner,
        attestation,
        precision_defaulted,
        observation_planes,
        apertures,
        tracking_domains,
        event_capacity,
    ) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.clone(),
            handle_ref.apertures.clone(),
            handle_ref.tracking_domains.clone(),
            handle_ref.event_capacity,
        )
    };
    let (state, info, particles, statuses, events, conservation) = py
        .allow_threads(move || {
            let runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v2 mutex was poisoned".to_owned(),
                )
            })?;
            let state = runtime.state();
            let info = runtime.info()?;
            let particles = match info.backend {
                NativeTransportSessionBackend::Cpu => Some(runtime.particles()?),
                NativeTransportSessionBackend::Cuda { .. }
                    if state == NativeTransportSessionV2State::Completed =>
                {
                    Some(runtime.particles()?)
                }
                NativeTransportSessionBackend::Cuda { .. } => None,
            };
            Ok::<_, SimulationError>((
                state,
                info,
                particles,
                runtime.particle_statuses().to_vec(),
                runtime.events().to_vec(),
                runtime
                    .maximum_relative_kinetic_energy_drift_by_particle()
                    .map(<[f64]>::to_vec),
            ))
        })
        .map_err(to_python_error)?;
    if event_capacity != info.event_capacity {
        return Err(PyRuntimeError::new_err(
            "native transport session v2 handle event capacity disagrees with resident info",
        ));
    }
    let result = PyDict::new_bound(py);
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item(
        "metadata",
        native_transport_v2_info_to_python(
            py,
            &attestation,
            info,
            state,
            &events,
            precision_defaulted,
            observation_planes.len(),
            apertures.len(),
            &tracking_domains,
        )?,
    )?;
    result.set_item(
        "events",
        native_transport_v2_events_to_python(
            py,
            &events,
            &observation_planes,
            &apertures,
            &tracking_domains,
        )?,
    )?;
    native_transport_v2_set_particle_state(
        py,
        &result,
        particles.as_ref(),
        &statuses,
        state == NativeTransportSessionV2State::Completed,
    )?;
    native_transport_v2_set_conservation(&result, conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn native_transport_session_v3_info(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV3>,
) -> PyResult<PyObject> {
    let (
        inner,
        attestation,
        precision_defaulted,
        observation_planes,
        apertures,
        tracking_domains,
        event_capacity,
    ) = {
        let handle_ref = handle.borrow(py);
        (
            handle_ref.inner.clone(),
            handle_ref.attestation.clone(),
            handle_ref.precision_defaulted,
            handle_ref.observation_planes.clone(),
            handle_ref.apertures.clone(),
            handle_ref.tracking_domains.clone(),
            handle_ref.event_capacity,
        )
    };
    let (state, info, particles, statuses, events, conservation) = py
        .allow_threads(move || {
            let runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v3 mutex was poisoned".to_owned(),
                )
            })?;
            let state = runtime.state();
            let info = runtime.info()?;
            let particles = match info.base.backend {
                NativeTransportSessionBackend::Cpu => Some(runtime.particles()?),
                NativeTransportSessionBackend::Cuda { .. }
                    if state == NativeTransportSessionV2State::Completed =>
                {
                    Some(runtime.particles()?)
                }
                NativeTransportSessionBackend::Cuda { .. } => None,
            };
            Ok::<_, SimulationError>((
                state,
                info,
                particles,
                runtime.particle_statuses().to_vec(),
                runtime.events().to_vec(),
                runtime
                    .maximum_relative_kinetic_energy_drift_by_particle()
                    .map(<[f64]>::to_vec),
            ))
        })
        .map_err(to_python_error)?;
    if event_capacity != info.base.event_capacity {
        return Err(PyRuntimeError::new_err(
            "native transport session v3 handle event capacity disagrees with resident info",
        ));
    }
    let result = PyDict::new_bound(py);
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item(
        "metadata",
        native_transport_v3_info_to_python(
            py,
            &attestation,
            info,
            state,
            &events,
            precision_defaulted,
            observation_planes.len(),
            apertures.len(),
            &tracking_domains,
        )?,
    )?;
    result.set_item(
        "events",
        native_transport_v2_events_to_python(
            py,
            &events,
            &observation_planes,
            &apertures,
            &tracking_domains,
        )?,
    )?;
    native_transport_v2_set_particle_state(
        py,
        &result,
        particles.as_ref(),
        &statuses,
        state == NativeTransportSessionV2State::Completed,
    )?;
    native_transport_v2_set_conservation(&result, conservation.as_deref())?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn close_native_transport_session_v2(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV2>,
) -> PyResult<PyObject> {
    let inner = {
        let handle_ref = handle.borrow(py);
        handle_ref.inner.clone()
    };
    let already_closed = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v2 mutex was poisoned".to_owned(),
                )
            })?;
            runtime.close()
        })
        .map_err(to_python_error)?;
    let result = PyDict::new_bound(py);
    result.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V2_VERSION)?;
    result.set_item("state", "closed")?;
    result.set_item("already_closed", already_closed)?;
    Ok(result.into_py(py))
}

#[pyfunction]
#[pyo3(signature = (handle))]
fn close_native_transport_session_v3(
    py: Python<'_>,
    handle: Py<PyNativeTransportSessionV3>,
) -> PyResult<PyObject> {
    let inner = {
        let handle_ref = handle.borrow(py);
        handle_ref.inner.clone()
    };
    let already_closed = py
        .allow_threads(move || {
            let mut runtime = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "native transport session v3 mutex was poisoned".to_owned(),
                )
            })?;
            runtime.close()
        })
        .map_err(to_python_error)?;
    let result = PyDict::new_bound(py);
    result.set_item("contract_version", NATIVE_TRANSPORT_SESSION_V3_VERSION)?;
    result.set_item("state", "closed")?;
    result.set_item("already_closed", already_closed)?;
    Ok(result.into_py(py))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    positions,
    momenta,
    x_axis,
    y_axis,
    z_axis,
    electric_field,
    magnetic_field,
    charge_c,
    mass_kg,
    dt_s,
    steps,
    remainder_dt_s = 0.0,
    out_of_bounds = "error",
    backend = "cpu",
    precision = "float64",
    device_index = 0,
    integrator = "boris"
))]
fn run_rectilinear_map_fields(
    py: Python<'_>,
    positions: Vec<(f64, f64, f64)>,
    momenta: Vec<(f64, f64, f64)>,
    x_axis: Vec<f64>,
    y_axis: Vec<f64>,
    z_axis: Vec<f64>,
    electric_field: Vec<(f64, f64, f64)>,
    magnetic_field: Vec<(f64, f64, f64)>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    steps: u64,
    remainder_dt_s: f64,
    out_of_bounds: &str,
    backend: &str,
    precision: &str,
    device_index: usize,
    integrator: &str,
) -> PyResult<PyObject> {
    let precision = precision.parse::<Precision>().map_err(to_python_error)?;
    let integrator = integrator.parse::<Integrator>().map_err(to_python_error)?;
    let out_of_bounds = out_of_bounds
        .parse::<MapOutOfBoundsPolicy>()
        .map_err(to_python_error)?;
    let positions: Vec<[f64; 3]> = positions.into_iter().map(|(x, y, z)| [x, y, z]).collect();
    let momenta: Vec<[f64; 3]> = momenta
        .into_iter()
        .map(|(px, py, pz)| [px, py, pz])
        .collect();
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let map = RectilinearFieldMap {
        x_m: x_axis,
        y_m: y_axis,
        z_m: z_axis,
        electric_v_per_m: electric_field
            .into_iter()
            .map(|(x, y, z)| [x, y, z])
            .collect(),
        magnetic_t: magnetic_field
            .into_iter()
            .map(|(x, y, z)| [x, y, z])
            .collect(),
        out_of_bounds,
    };
    map.validate().map_err(to_python_error)?;
    let grid_shape = map.grid_shape();
    let resident_map_bytes = map.resident_map_bytes(precision).map_err(to_python_error)?;
    let config = SimulationConfig {
        charge_c,
        mass_kg,
        dt_s,
        steps,
    };
    let normalized_backend = backend.to_ascii_lowercase();
    let requested_backend = normalized_backend.clone();
    let outcome = match normalized_backend.as_str() {
        "cpu" => py.allow_threads(move || {
            run_rectilinear_map_cpu_with_precision(
                particles,
                map,
                config,
                remainder_dt_s,
                integrator,
                precision,
            )
        }),
        "cuda" | "gpu" => py.allow_threads(move || {
            run_rectilinear_map_cuda_with_precision(
                particles,
                map,
                config,
                remainder_dt_s,
                integrator,
                precision,
                device_index,
            )
        }),
        "auto" => {
            let cuda_selection = match cuda_device_count() {
                Ok(count) if count > 0 => Ok(()),
                Ok(_) => Err("CUDA runtime reported no visible devices".to_owned()),
                Err(error) => Err(error.to_string()),
            };
            match cuda_selection {
                Ok(()) => py.allow_threads(move || {
                    run_rectilinear_map_cuda_with_precision(
                        particles,
                        map,
                        config,
                        remainder_dt_s,
                        integrator,
                        precision,
                        device_index,
                    )
                }),
                Err(reason) => py
                    .allow_threads(move || {
                        run_rectilinear_map_cpu_with_precision(
                            particles,
                            map,
                            config,
                            remainder_dt_s,
                            integrator,
                            precision,
                        )
                    })
                    .map(|mut cpu_outcome| {
                        cpu_outcome.metadata.backend_requested = "auto".to_owned();
                        cpu_outcome.metadata.selection_reason = format!(
                            "auto selected CPU {} rectilinear-map backend because CUDA was unavailable: {reason}; {}",
                            precision.as_str(), cpu_outcome.metadata.selection_reason
                        );
                        cpu_outcome
                    }),
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
            )))
        }
    }
    .map_err(to_python_error)?;
    let mut outcome = outcome;
    if requested_backend != "auto" {
        outcome.metadata.backend_requested = requested_backend;
        if backend.eq_ignore_ascii_case("gpu") {
            outcome.metadata.selection_reason = format!(
                "GPU alias resolved to explicit CUDA {} rectilinear-map backend; {}",
                precision.as_str(),
                outcome.metadata.selection_reason
            );
        }
    } else if outcome.metadata.backend_used.as_str() == "cuda" {
        outcome.metadata.backend_requested = "auto".to_owned();
        outcome.metadata.selection_reason = format!(
            "auto selected CUDA {} rectilinear-map backend because a compatible device was available; {}",
            precision.as_str(), outcome.metadata.selection_reason
        );
    }
    map_outcome_to_python(
        py,
        outcome,
        grid_shape,
        out_of_bounds,
        remainder_dt_s,
        resident_map_bytes,
    )
}

fn static_program_outcome_to_python(
    py: Python<'_>,
    outcome: SimulationOutcome,
    glaser_field_count: usize,
    remainder_dt_s: f64,
) -> PyResult<PyObject> {
    let result = outcome_to_python(py, outcome)?;
    let result_dict = result.bind(py).downcast::<PyDict>()?;
    let metadata = result_dict
        .get_item("metadata")?
        .ok_or_else(|| PyRuntimeError::new_err("native result omitted metadata"))?;
    let metadata = metadata.downcast::<PyDict>()?;
    let field_term_count = glaser_field_count
        .checked_add(1)
        .ok_or_else(|| PyRuntimeError::new_err("static field program term count overflowed"))?;
    let mut opcode_order = Vec::with_capacity(field_term_count);
    opcode_order.push("uniform_sum".to_owned());
    opcode_order.extend((0..glaser_field_count).map(|index| format!("glaser[{index}]")));

    metadata.set_item("field_model", "static_field_program_v1")?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_ABI_VERSION)?;
    metadata.set_item("uniform_aggregate_count", 1)?;
    metadata.set_item("glaser_field_count", glaser_field_count)?;
    metadata.set_item("field_term_count", field_term_count)?;
    metadata.set_item("opcode_order", opcode_order)?;
    metadata.set_item(
        "superposition_order",
        "uniform aggregate first, followed by Glaser terms in exact submitted order",
    )?;
    metadata.set_item("program_order_preserved", true)?;
    metadata.set_item("remainder_dt_s", remainder_dt_s)?;
    metadata.set_item("has_remainder_step", remainder_dt_s > 0.0)?;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn static_program_v2_outcome_to_python(
    py: Python<'_>,
    outcome: SimulationOutcome,
    descriptor_version: String,
    payload_sha256: String,
    opcode_order: Vec<String>,
    source_field_names: Vec<String>,
    typed_counts: [usize; 4],
    remainder_dt_s: f64,
) -> PyResult<PyObject> {
    let result = outcome_to_python(py, outcome)?;
    let result_dict = result.bind(py).downcast::<PyDict>()?;
    let metadata = result_dict
        .get_item("metadata")?
        .ok_or_else(|| PyRuntimeError::new_err("native result omitted metadata"))?;
    let metadata = metadata.downcast::<PyDict>()?;
    metadata.set_item("field_model", "static_field_program_v2")?;
    metadata.set_item("program_abi_version", STATIC_FIELD_PROGRAM_V2_ABI_VERSION)?;
    metadata.set_item("descriptor_version", descriptor_version)?;
    metadata.set_item("payload_sha256", payload_sha256.clone())?;
    metadata.set_item("program_payload_sha256", payload_sha256)?;
    metadata.set_item("descriptor_digest_verified", true)?;
    metadata.set_item(
        "descriptor_digest_verification",
        "SHA-256 recomputed over canonical Python JSON before typed parsing",
    )?;
    metadata.set_item("field_term_count", opcode_order.len())?;
    metadata.set_item("opcode_count", opcode_order.len())?;
    metadata.set_item("opcode_order", opcode_order)?;
    metadata.set_item("source_field_names", source_field_names)?;
    metadata.set_item("uniform_field_count", typed_counts[0])?;
    metadata.set_item("glaser_field_count", typed_counts[1])?;
    metadata.set_item("parallel_plate_gap_field_count", typed_counts[2])?;
    metadata.set_item("magnetic_multipole_field_count", typed_counts[3])?;
    metadata.set_item("program_order_preserved", true)?;
    metadata.set_item(
        "superposition_order",
        "exact active-field declaration-order componentwise left fold",
    )?;
    metadata.set_item("remainder_dt_s", remainder_dt_s)?;
    metadata.set_item("has_remainder_step", remainder_dt_s > 0.0)?;
    metadata.set_item("raw_batch_call", true)?;
    metadata.set_item("within_call_program_and_state_residency", true)?;
    metadata.set_item("cross_call_program_residency", false)?;
    metadata.set_item("cross_call_particle_state_residency", false)?;
    metadata.set_item(
        "program_nonclaims",
        [
            "no_cross_call_program_handle_or_cache",
            "no_cross_call_particle_state_residency",
            "no_native_event_orchestration",
        ],
    )?;
    Ok(result)
}

fn map_outcome_to_python(
    py: Python<'_>,
    outcome: SimulationOutcome,
    grid_shape: [usize; 3],
    out_of_bounds: MapOutOfBoundsPolicy,
    remainder_dt_s: f64,
    resident_map_bytes: usize,
) -> PyResult<PyObject> {
    let result = outcome_to_python(py, outcome)?;
    let result_dict = result.bind(py).downcast::<PyDict>()?;
    let metadata = result_dict
        .get_item("metadata")?
        .ok_or_else(|| PyRuntimeError::new_err("native result omitted metadata"))?;
    let metadata = metadata.downcast::<PyDict>()?;
    metadata.set_item("field_model", "rectilinear_field_map")?;
    metadata.set_item("interpolation", "componentwise_trilinear")?;
    metadata.set_item("map_layout", "c_order_xyz_components")?;
    metadata.set_item("out_of_bounds", out_of_bounds.as_str())?;
    metadata.set_item("grid_shape", grid_shape)?;
    metadata.set_item("remainder_dt_s", remainder_dt_s)?;
    metadata.set_item("resident_map_bytes", resident_map_bytes)?;
    metadata.set_item(
        "map_storage_precision",
        if outcome_precision_is_f64(metadata)? {
            "float64"
        } else {
            "float32"
        },
    )?;
    Ok(result)
}

fn outcome_precision_is_f64(metadata: &Bound<'_, PyDict>) -> PyResult<bool> {
    let precision = metadata
        .get_item("precision")?
        .ok_or_else(|| PyRuntimeError::new_err("native result omitted precision metadata"))?;
    precision
        .extract::<String>()
        .map(|value| value == "float64")
}

fn outcome_to_python(py: Python<'_>, outcome: SimulationOutcome) -> PyResult<PyObject> {
    let result = PyDict::new_bound(py);
    let positions: Vec<(f64, f64, f64)> = outcome
        .particles
        .positions_aos()
        .into_iter()
        .map(|value| (value[0], value[1], value[2]))
        .collect();
    let momenta: Vec<(f64, f64, f64)> = outcome
        .particles
        .momenta_aos()
        .into_iter()
        .map(|value| (value[0], value[1], value[2]))
        .collect();
    result.set_item("positions", positions)?;
    result.set_item("momenta", momenta)?;

    let diagnostics = PyDict::new_bound(py);
    diagnostics.set_item("particle_count", outcome.diagnostics.particle_count)?;
    diagnostics.set_item("steps", outcome.diagnostics.steps)?;
    diagnostics.set_item("simulated_time_s", outcome.diagnostics.simulated_time_s)?;
    diagnostics.set_item(
        "initial_kinetic_energy_j",
        energy_summary_to_python(py, outcome.diagnostics.initial_kinetic_energy)?,
    )?;
    diagnostics.set_item(
        "final_kinetic_energy_j",
        energy_summary_to_python(py, outcome.diagnostics.final_kinetic_energy)?,
    )?;
    diagnostics.set_item(
        "max_abs_energy_work_residual_j",
        outcome.diagnostics.max_abs_energy_work_residual_j,
    )?;
    diagnostics.set_item(
        "max_relative_energy_work_residual",
        outcome.diagnostics.max_relative_energy_work_residual,
    )?;
    diagnostics.set_item(
        "max_relative_magnetic_energy_drift",
        outcome.diagnostics.max_relative_magnetic_energy_drift,
    )?;
    diagnostics.set_item("all_outputs_finite", outcome.diagnostics.all_outputs_finite)?;
    result.set_item("diagnostics", diagnostics)?;

    let metadata = PyDict::new_bound(py);
    metadata.set_item("backend_requested", outcome.metadata.backend_requested)?;
    metadata.set_item("backend_used", outcome.metadata.backend_used.as_str())?;
    metadata.set_item("precision", outcome.metadata.precision)?;
    metadata.set_item("state_precision", outcome.metadata.state_precision)?;
    metadata.set_item("field_precision", outcome.metadata.field_precision)?;
    metadata.set_item(
        "diagnostics_precision",
        outcome.metadata.diagnostics_precision,
    )?;
    metadata.set_item("precision_contract", outcome.metadata.precision_contract)?;
    metadata.set_item("integrator", outcome.metadata.integrator.as_str())?;
    metadata.set_item("physical_model", outcome.metadata.physical_model)?;
    metadata.set_item("numerical_method", outcome.metadata.numerical_method)?;
    metadata.set_item(
        "state_time_centering",
        outcome.metadata.state_time_centering,
    )?;
    metadata.set_item(
        "field_representation",
        outcome.metadata.field_representation,
    )?;
    metadata.set_item("deterministic", outcome.metadata.deterministic)?;
    metadata.set_item("approximations", outcome.metadata.approximations)?;
    metadata.set_item("selection_reason", outcome.metadata.selection_reason)?;
    metadata.set_item("units", {
        let units = PyDict::new_bound(py);
        units.set_item("positions", "m")?;
        units.set_item("momenta", "kg m s^-1")?;
        units.set_item("electric_field", "V m^-1")?;
        units.set_item("magnetic_field", "T")?;
        units.set_item("charge", "C")?;
        units.set_item("mass", "kg")?;
        units.set_item("time", "s")?;
        units
    })?;
    result.set_item("metadata", metadata)?;
    Ok(result.into_py(py))
}

fn energy_summary_to_python(py: Python<'_>, summary: EnergySummary) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("minimum", summary.minimum_j)?;
    result.set_item("maximum", summary.maximum_j)?;
    result.set_item("mean", summary.mean_j)?;
    Ok(result)
}

pub(crate) fn to_python_error(error: SimulationError) -> PyErr {
    match error {
        SimulationError::InvalidInput(message) => PyValueError::new_err(message),
        SimulationError::BackendUnavailable(message) | SimulationError::BackendFailure(message) => {
            PyRuntimeError::new_err(message)
        }
        SimulationError::NumericalFailure(message) => PyFloatingPointError::new_err(message),
    }
}

#[pymodule]
fn tembeam_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::round_lens_map::register(module)?;
    crate::python_phasor_map::register(module.py(), module)?;
    crate::python_time_transport::register(module)?;
    module.add_class::<PyPreparedStaticFieldProgramV2>()?;
    module.add_class::<PyNativeTransportSessionV1>()?;
    module.add_class::<PyNativeTransportSessionV2>()?;
    module.add_class::<PyNativeTransportSessionV3>()?;
    module.add_function(wrap_pyfunction!(backend_report, module)?)?;
    module.add_function(wrap_pyfunction!(run_uniform_fields, module)?)?;
    module.add_function(wrap_pyfunction!(run_glaser_fields, module)?)?;
    module.add_function(wrap_pyfunction!(run_rectilinear_map_fields, module)?)?;
    module.add_function(wrap_pyfunction!(run_static_field_program_v1, module)?)?;
    module.add_function(wrap_pyfunction!(run_static_field_program_v2, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_static_field_program_v2, module)?)?;
    module.add_function(wrap_pyfunction!(
        run_prepared_static_field_program_v2,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        release_prepared_static_field_program_v2,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        create_native_transport_session_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        advance_native_transport_session_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_transport_session_v1_info, module)?)?;
    module.add_function(wrap_pyfunction!(close_native_transport_session_v1, module)?)?;
    module.add_function(wrap_pyfunction!(
        create_native_transport_session_v2,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        advance_native_transport_session_v2,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_transport_session_v2_info, module)?)?;
    module.add_function(wrap_pyfunction!(close_native_transport_session_v2, module)?)?;
    module.add_function(wrap_pyfunction!(attest_static_field_program_v3, module)?)?;
    module.add_function(wrap_pyfunction!(
        create_native_transport_session_v3,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        advance_native_transport_session_v3,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_transport_session_v3_info, module)?)?;
    module.add_function(wrap_pyfunction!(close_native_transport_session_v3, module)?)?;
    module.add("SPEED_OF_LIGHT_M_PER_S", crate::SPEED_OF_LIGHT_M_PER_S)?;
    module.add("ELECTRON_MASS_KG", crate::ELECTRON_MASS_KG)?;
    module.add("ELECTRON_CHARGE_C", crate::ELECTRON_CHARGE_C)?;
    Ok(())
}
