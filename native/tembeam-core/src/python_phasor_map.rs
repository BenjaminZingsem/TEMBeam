//! Bounded Python access to the import-canonical electric phasor-map sampler.
//!
//! This deliberately exposes field queries only.  It does not make phasor maps
//! a trajectory field model or a public high-level descriptor schema.

use pyo3::exceptions::{PyFloatingPointError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use std::sync::{Arc, Mutex};

use crate::core::SimulationError;
use crate::phasor_map::{ElectricPhasorMapV1, ElectricPhasorSignV1, PreparedElectricPhasorMapV1};

#[cfg(feature = "cuda")]
use crate::phasor_map_cuda::{
    ElectricPhasorFieldPrecisionV1, ElectricPhasorMapCudaInfoV1, PreparedCudaElectricPhasorMapV1,
};

/// An owner is private so the CUDA handle cannot be shared outside the mutex.
enum PhasorMapOwner {
    Cpu(PreparedElectricPhasorMapV1),
    #[cfg(feature = "cuda")]
    Cuda(PreparedCudaElectricPhasorMapV1),
}

impl PhasorMapOwner {
    fn sample(
        &mut self,
        positions_m: &[[f64; 3]],
        times_s: &[f64],
    ) -> Result<Vec<[f64; 3]>, SimulationError> {
        match self {
            Self::Cpu(owner) => {
                if positions_m.len() != times_s.len() {
                    return Err(SimulationError::InvalidInput(
                        "electric phasor map position/time lengths differ".to_owned(),
                    ));
                }
                positions_m
                    .iter()
                    .zip(times_s)
                    .map(|(position, time_s)| {
                        owner
                            .sample(*position, *time_s)
                            .map(|(electric, _)| electric)
                    })
                    .collect()
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.sample_electric(positions_m, times_s),
        }
    }

    fn close(&mut self) -> Result<(), SimulationError> {
        match self {
            Self::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.close(),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_info(&self) -> Option<ElectricPhasorMapCudaInfoV1> {
        match self {
            Self::Cpu(_) => None,
            Self::Cuda(owner) => Some(owner.info()),
        }
    }
}

/// A validated field-query owner.  The `Option` makes `close()` idempotent,
/// while the mutex serializes access to the non-`Sync` CUDA owner.
#[pyclass(module = "tembeam_core", name = "PreparedElectricPhasorMapV1")]
pub(crate) struct PyPreparedElectricPhasorMapV1 {
    inner: Arc<Mutex<Option<PhasorMapOwner>>>,
    source_content_sha256: String,
    storage_identity_sha256: Option<String>,
    backend_used: &'static str,
    field_precision: &'static str,
}

fn to_python_error(error: SimulationError) -> PyErr {
    match error {
        SimulationError::InvalidInput(message) => PyValueError::new_err(message),
        SimulationError::BackendUnavailable(message) | SimulationError::BackendFailure(message) => {
            PyRuntimeError::new_err(message)
        }
        SimulationError::NumericalFailure(message) => PyFloatingPointError::new_err(message),
    }
}

fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

pub(crate) fn f64_values(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    f64_values_with_finiteness(value, name, true)
}

/// Query values are intentionally not rejected at Python-conversion time:
/// the sampler diagnoses non-finite coordinates/times as numerical failures.
fn query_f64_values(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    f64_values_with_finiteness(value, name, false)
}

fn f64_values_with_finiteness(
    value: &Bound<'_, PyAny>,
    name: &str,
    require_finite: bool,
) -> PyResult<Vec<f64>> {
    let iterator = value.iter().map_err(|_| {
        invalid(format!(
            "{name} must be a one-dimensional finite numeric sequence"
        ))
    })?;
    let mut result = Vec::new();
    for (index, item) in iterator.enumerate() {
        let item = item.map_err(|_| invalid(format!("{name} could not be iterated")))?;
        let scalar = item
            .extract::<f64>()
            .map_err(|_| invalid(format!("{name}[{index}] must be a finite numeric scalar")))?;
        if require_finite && !scalar.is_finite() {
            return Err(invalid(format!("{name}[{index}] must be finite")));
        }
        result.push(scalar);
    }
    Ok(result)
}

pub(crate) fn f64_rows3(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    f64_rows3_with_finiteness(value, name, true)
}

fn query_f64_rows3(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    f64_rows3_with_finiteness(value, name, false)
}

fn f64_rows3_with_finiteness(
    value: &Bound<'_, PyAny>,
    name: &str,
    require_finite: bool,
) -> PyResult<Vec<[f64; 3]>> {
    let iterator = value
        .iter()
        .map_err(|_| invalid(format!("{name} must be an N-by-3 finite numeric sequence")))?;
    let mut result = Vec::new();
    for (row_index, row) in iterator.enumerate() {
        let row = row.map_err(|_| invalid(format!("{name} could not be iterated")))?;
        let values =
            f64_values_with_finiteness(&row, &format!("{name}[{row_index}]"), require_finite)?;
        if values.len() != 3 {
            return Err(invalid(format!(
                "{name}[{row_index}] must contain exactly 3 values, got {}",
                values.len()
            )));
        }
        result.push([values[0], values[1], values[2]]);
    }
    Ok(result)
}

pub(crate) fn parse_sign(value: &str) -> PyResult<ElectricPhasorSignV1> {
    match value {
        "-iwt" => Ok(ElectricPhasorSignV1::Negative),
        "+iwt" => Ok(ElectricPhasorSignV1::Positive),
        _ => Err(invalid(format!(
            "phasor_sign must be `-iwt` or `+iwt`, got `{value}`"
        ))),
    }
}

fn parse_precision(value: &str) -> PyResult<&'static str> {
    match value {
        "float64" => Ok("float64"),
        "float32" => Ok("float32"),
        _ => Err(invalid(format!(
            "field_precision must be `float64` or `float32`, got `{value}`"
        ))),
    }
}

#[pymethods]
impl PyPreparedElectricPhasorMapV1 {
    /// Batch sample global positions at their individual absolute times.
    fn sample(
        &self,
        py: Python<'_>,
        positions_m: &Bound<'_, PyAny>,
        times_s: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        let positions_m = query_f64_rows3(positions_m, "positions_m")?;
        let times_s = query_f64_values(times_s, "times_s")?;
        if positions_m.len() != times_s.len() {
            return Err(invalid(format!(
                "positions_m has {} rows but times_s has {} values",
                positions_m.len(),
                times_s.len()
            )));
        }
        let count = times_s.len();
        let inner = self.inner.clone();
        let electric = py
            .allow_threads(move || {
                let mut owner = inner.lock().map_err(|_| {
                    SimulationError::BackendFailure(
                        "electric phasor map owner mutex was poisoned".to_owned(),
                    )
                })?;
                owner
                    .as_mut()
                    .ok_or_else(|| {
                        SimulationError::InvalidInput(
                            "electric phasor map owner is closed".to_owned(),
                        )
                    })?
                    .sample(&positions_m, &times_s)
            })
            .map_err(to_python_error)?;
        let result = PyDict::new_bound(py);
        result.set_item("electric_v_per_m", electric)?;
        result.set_item("magnetic_t", vec![[0.0_f64; 3]; count])?;
        Ok(result.into_py(py))
    }

    /// Return immutable identity/contract information and live CUDA telemetry.
    fn info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let owner = self.inner.lock().map_err(|_| {
            to_python_error(SimulationError::BackendFailure(
                "electric phasor map owner mutex was poisoned".to_owned(),
            ))
        })?;
        let result = PyDict::new_bound(py);
        result.set_item("source_content_sha256", &self.source_content_sha256)?;
        result.set_item("storage_identity_sha256", &self.storage_identity_sha256)?;
        result.set_item("backend_used", self.backend_used)?;
        result.set_item("field_precision", self.field_precision)?;
        result.set_item("coordinate_precision", "float64")?;
        result.set_item("phase_precision", "float64")?;
        result.set_item("magnetic_field_policy", "exact_zero")?;
        result.set_item("trajectory_execution", false)?;
        result.set_item("closed", owner.is_none())?;

        #[cfg(feature = "cuda")]
        if let Some(cuda) = owner.as_ref().and_then(PhasorMapOwner::cuda_info) {
            result.set_item("cuda_abi_version", cuda.abi_version)?;
            result.set_item("device_index", cuda.device_index)?;
            result.set_item("field_scalar_bytes", cuda.field_scalar_bytes)?;
            result.set_item("resident_map_bytes", cuda.resident_map_bytes)?;
            result.set_item("map_upload_count", cuda.map_upload_count)?;
            result.set_item("sample_call_count", cuda.sample_call_count)?;
            result.set_item("query_upload_count", cuda.query_upload_count)?;
            result.set_item("query_download_count", cuda.query_download_count)?;
            result.set_item("query_upload_bytes", cuda.query_upload_bytes)?;
            result.set_item("query_download_bytes", cuda.query_download_bytes)?;
        }
        Ok(result.into_py(py))
    }

    /// Close the owner.  Repeated close calls are harmless.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let inner = self.inner.clone();
        py.allow_threads(move || {
            let mut owner = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "electric phasor map owner mutex was poisoned".to_owned(),
                )
            })?;
            if let Some(mut owner_value) = owner.take() {
                owner_value.close()?;
            }
            Ok::<(), SimulationError>(())
        })
        .map_err(to_python_error)
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    *,
    x_local_m,
    y_local_m,
    z_local_m,
    electric_real_global_v_per_m_peak,
    electric_imag_global_v_per_m_peak,
    rotation_local_to_global,
    translation_global_m,
    frequency_hz,
    phase_at_reference_rad = 0.0,
    reference_time_s = 0.0,
    phasor_sign = "-iwt",
    backend = "cpu",
    field_precision = "float64",
    device_index = 0
))]
fn prepare_electric_phasor_map_v1(
    py: Python<'_>,
    x_local_m: &Bound<'_, PyAny>,
    y_local_m: &Bound<'_, PyAny>,
    z_local_m: &Bound<'_, PyAny>,
    electric_real_global_v_per_m_peak: &Bound<'_, PyAny>,
    electric_imag_global_v_per_m_peak: &Bound<'_, PyAny>,
    rotation_local_to_global: &Bound<'_, PyAny>,
    translation_global_m: &Bound<'_, PyAny>,
    frequency_hz: f64,
    phase_at_reference_rad: f64,
    reference_time_s: f64,
    phasor_sign: &str,
    backend: &str,
    field_precision: &str,
    device_index: usize,
) -> PyResult<Py<PyPreparedElectricPhasorMapV1>> {
    if !frequency_hz.is_finite()
        || !phase_at_reference_rad.is_finite()
        || !reference_time_s.is_finite()
    {
        return Err(invalid(
            "frequency_hz, phase_at_reference_rad, and reference_time_s must be finite Python floats",
        ));
    }
    let rotation = f64_rows3(rotation_local_to_global, "rotation_local_to_global")?;
    if rotation.len() != 3 {
        return Err(invalid(format!(
            "rotation_local_to_global must have exactly 3 rows, got {}",
            rotation.len()
        )));
    }
    let translation = f64_values(translation_global_m, "translation_global_m")?;
    if translation.len() != 3 {
        return Err(invalid(format!(
            "translation_global_m must contain exactly 3 values, got {}",
            translation.len()
        )));
    }
    let map = ElectricPhasorMapV1 {
        x_local_m: f64_values(x_local_m, "x_local_m")?,
        y_local_m: f64_values(y_local_m, "y_local_m")?,
        z_local_m: f64_values(z_local_m, "z_local_m")?,
        electric_real_global_v_per_m_peak: f64_rows3(
            electric_real_global_v_per_m_peak,
            "electric_real_global_v_per_m_peak",
        )?,
        electric_imag_global_v_per_m_peak: f64_rows3(
            electric_imag_global_v_per_m_peak,
            "electric_imag_global_v_per_m_peak",
        )?,
        rotation_local_to_global: [rotation[0], rotation[1], rotation[2]],
        translation_global_m: [translation[0], translation[1], translation[2]],
        frequency_hz,
        phase_at_reference_rad,
        reference_time_s,
        phasor_sign: parse_sign(phasor_sign)?,
    };
    let field_precision = parse_precision(field_precision)?;
    let backend = backend.to_ascii_lowercase();
    let (owner, source_content_sha256, storage_identity_sha256, backend_used) = match backend
        .as_str()
    {
        "cpu" => {
            if field_precision != "float64" {
                return Err(invalid(
                    "electric phasor map CPU backend supports field_precision `float64` only",
                ));
            }
            let prepared = py
                .allow_threads(move || map.prepare())
                .map_err(to_python_error)?;
            let source_content_sha256 = prepared.content_sha256().to_owned();
            (
                PhasorMapOwner::Cpu(prepared),
                source_content_sha256,
                None,
                "cpu",
            )
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let precision = match field_precision {
                    "float64" => ElectricPhasorFieldPrecisionV1::Float64,
                    "float32" => ElectricPhasorFieldPrecisionV1::Float32,
                    _ => unreachable!("precision was validated above"),
                };
                let prepared = py
                    .allow_threads(move || {
                        PreparedCudaElectricPhasorMapV1::new(&map, precision, device_index)
                    })
                    .map_err(to_python_error)?;
                let source_content_sha256 = prepared.source_content_sha256().to_owned();
                let storage_identity_sha256 = Some(prepared.storage_identity_sha256().to_owned());
                (
                    PhasorMapOwner::Cuda(prepared),
                    source_content_sha256,
                    storage_identity_sha256,
                    "cuda",
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (map, device_index);
                return Err(to_python_error(SimulationError::BackendUnavailable(
                    "electric phasor CUDA support was not compiled; rebuild with Cargo feature `cuda`"
                        .to_owned(),
                )));
            }
        }
        "gpu" | "auto" => {
            return Err(invalid(
                "electric phasor map backend must be explicit `cpu` or `cuda`; gpu aliases and auto selection are unsupported",
            ));
        }
        _ => {
            return Err(invalid(format!(
                "unknown electric phasor map backend `{backend}`; expected `cpu` or `cuda`"
            )));
        }
    };
    Py::new(
        py,
        PyPreparedElectricPhasorMapV1 {
            inner: Arc::new(Mutex::new(Some(owner))),
            source_content_sha256,
            storage_identity_sha256,
            backend_used,
            field_precision,
        },
    )
}

pub(crate) fn register(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = py;
    module.add_class::<PyPreparedElectricPhasorMapV1>()?;
    module.add_function(wrap_pyfunction!(prepare_electric_phasor_map_v1, module)?)?;
    Ok(())
}
