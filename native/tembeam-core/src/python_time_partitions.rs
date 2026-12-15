//! Private, stateless packed CPU time-partition qualification binding.
//!
//! It prepares an immutable field program and publishes only complete batches.
//! There is no accepted transport state, geometry, or GPU partition route.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyList, PyLong, PyModule};
use std::str::FromStr;
use std::sync::Arc;

use crate::core::{Integrator, SimulationError};
use crate::python::to_python_error;
use crate::python_time_transport::parse_program_terms;
use crate::time_fields::PreparedCpuTimeDependentFieldProgramV1;
use crate::time_partitions::evaluate_cpu_packed_time_partitions;

pub(crate) const STAGE_COLUMNS: [&str; 26] = [
    "start_time_s",
    "end_time_s",
    "midpoint_time_s",
    "dt_s",
    "before_x_m",
    "before_y_m",
    "before_z_m",
    "before_px_kg_m_s",
    "before_py_kg_m_s",
    "before_pz_kg_m_s",
    "predicted_midpoint_x_m",
    "predicted_midpoint_y_m",
    "predicted_midpoint_z_m",
    "electric_x_v_per_m",
    "electric_y_v_per_m",
    "electric_z_v_per_m",
    "magnetic_x_t",
    "magnetic_y_t",
    "magnetic_z_t",
    "after_x_m",
    "after_y_m",
    "after_z_m",
    "after_px_kg_m_s",
    "after_py_kg_m_s",
    "after_pz_kg_m_s",
    "electric_work_j",
];
pub(crate) const ENDPOINT_COLUMNS: [&str; 7] = [
    "x_m",
    "y_m",
    "z_m",
    "px_kg_m_s",
    "py_kg_m_s",
    "pz_kg_m_s",
    "electric_work_j",
];

#[pyclass(module = "tembeam_core", name = "_CpuTimePartitionEvaluatorV1")]
struct PyCpuTimePartitionEvaluatorV1 {
    program: Arc<PreparedCpuTimeDependentFieldProgramV1>,
    charge_c: f64,
    mass_kg: f64,
    integrator: Integrator,
    integrator_name: &'static str,
}

fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn checked_count_bytes(count: usize, element_bytes: usize, label: &str) -> PyResult<()> {
    count
        .checked_mul(element_bytes)
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or_else(|| {
            to_python_error(SimulationError::BackendFailure(format!(
                "{label} exceeds addressable byte capacity"
            )))
        })
}

fn reserve_exact<T>(count: usize, label: &str) -> PyResult<Vec<T>> {
    checked_count_bytes(count, std::mem::size_of::<T>(), label)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        to_python_error(SimulationError::BackendFailure(format!(
            "cannot allocate {label}: {error}"
        )))
    })?;
    Ok(values)
}

fn required_len(value: &Bound<'_, PyAny>, label: &str) -> PyResult<usize> {
    value
        .len()
        .map_err(|_| invalid(format!("{label} must be a sized sequence")))
}

fn is_boolean_scalar(item: &Bound<'_, PyAny>) -> bool {
    item.is_instance_of::<PyBool>()
        || item
            .getattr("dtype")
            .and_then(|dtype| dtype.getattr("kind"))
            .and_then(|kind| kind.extract::<String>())
            .is_ok_and(|kind| kind == "b")
}

fn f64_item(item: &Bound<'_, PyAny>, label: &str, finite: bool) -> PyResult<f64> {
    if is_boolean_scalar(item) {
        return Err(invalid(format!(
            "{label} must be a numeric FP64 value, not bool"
        )));
    }
    if item.len().is_ok() {
        return Err(invalid(format!(
            "{label} must be a scalar numeric FP64 value"
        )));
    }
    let value = item
        .extract::<f64>()
        .map_err(|_| invalid(format!("{label} must be a numeric FP64 value")))?;
    if finite && !value.is_finite() {
        return Err(invalid(format!("{label} must be finite")));
    }
    Ok(value)
}

pub(crate) fn rows3(value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<[f64; 3]>> {
    let count = required_len(value, label)?;
    let mut rows = reserve_exact::<[f64; 3]>(count, label)?;
    for row_index in 0..count {
        let row = value
            .get_item(row_index)
            .map_err(|_| invalid(format!("{label}[{row_index}] is not indexable")))?;
        if required_len(&row, &format!("{label}[{row_index}]"))? != 3 {
            return Err(invalid(format!(
                "{label}[{row_index}] must have exactly 3 coordinates"
            )));
        }
        let mut copied = [0.0; 3];
        for (component, target) in copied.iter_mut().enumerate() {
            let item = row.get_item(component).map_err(|_| {
                invalid(format!(
                    "{label}[{row_index}][{component}] is not indexable"
                ))
            })?;
            *target = f64_item(&item, &format!("{label}[{row_index}][{component}]"), true)?;
        }
        rows.push(copied);
    }
    Ok(rows)
}

pub(crate) fn boundaries(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let count = required_len(value, "boundary_times_s")?;
    let mut copied = reserve_exact::<f64>(count, "boundary_times_s")?;
    for index in 0..count {
        let item = value
            .get_item(index)
            .map_err(|_| invalid(format!("boundary_times_s[{index}] is not indexable")))?;
        // Retain NaN/Inf here so the packed validator reports the row and
        // interval where its clock contract failed, before any field sample.
        copied.push(f64_item(
            &item,
            &format!("boundary_times_s[{index}]"),
            false,
        )?);
    }
    Ok(copied)
}

pub(crate) fn offsets(value: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let count = required_len(value, "boundary_offsets")?;
    let mut copied = reserve_exact::<u64>(count, "boundary_offsets")?;
    for index in 0..count {
        let item = value
            .get_item(index)
            .map_err(|_| invalid(format!("boundary_offsets[{index}] is not indexable")))?;
        if is_boolean_scalar(&item) {
            return Err(invalid(format!(
                "boundary_offsets[{index}] must be a u64 integer, not bool"
            )));
        }
        // __index__ is the integer protocol: unlike int(), it rejects exact-
        // integral floats and accepts NumPy integer scalars without truncation.
        let indexed = item
            .call_method0("__index__")
            .map_err(|_| invalid(format!("boundary_offsets[{index}] must be a u64 integer")))?;
        if !indexed.is_instance_of::<PyLong>() || indexed.is_instance_of::<PyBool>() {
            return Err(invalid(format!(
                "boundary_offsets[{index}] must be a u64 integer"
            )));
        }
        copied.push(indexed.extract::<u64>().map_err(|_| {
            invalid(format!(
                "boundary_offsets[{index}] is negative or exceeds u64"
            ))
        })?);
    }
    Ok(copied)
}

#[pymethods]
impl PyCpuTimePartitionEvaluatorV1 {
    #[pyo3(signature = (positions_m, momenta_kg_m_per_s, boundary_times_s, boundary_offsets))]
    fn evaluate(
        &self,
        py: Python<'_>,
        positions_m: &Bound<'_, PyAny>,
        momenta_kg_m_per_s: &Bound<'_, PyAny>,
        boundary_times_s: &Bound<'_, PyAny>,
        boundary_offsets: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        // Copy all potentially mutable Python buffers before releasing the GIL.
        let positions = rows3(positions_m, "positions_m")?;
        let momenta = rows3(momenta_kg_m_per_s, "momenta_kg_m_per_s")?;
        if positions.is_empty() || positions.len() != momenta.len() {
            return Err(invalid(
                "partition positions and momenta must be nonempty equal-length N-by-3 arrays",
            ));
        }
        let boundary_times = boundaries(boundary_times_s)?;
        let boundary_offsets = offsets(boundary_offsets)?;
        let program = Arc::clone(&self.program);
        let charge_c = self.charge_c;
        let mass_kg = self.mass_kg;
        let integrator = self.integrator;
        let (complete, boundary_times, boundary_offsets) = py
            .allow_threads(move || {
                let complete = evaluate_cpu_packed_time_partitions(
                    &program,
                    &positions,
                    &momenta,
                    charge_c,
                    mass_kg,
                    &boundary_times,
                    &boundary_offsets,
                    integrator,
                )?;
                Ok::<_, SimulationError>((complete, boundary_times, boundary_offsets))
            })
            .map_err(to_python_error)?;
        // Cancellation is a publication safe point, not prompt in-call cancel.
        py.check_signals()?;
        let result = PyDict::new_bound(py);
        result.set_item("schema", "tembeam.native_cpu_time_partitions.v1")?;
        result.set_item("backend", "cpu")?;
        result.set_item("field_precision", "float64")?;
        result.set_item("diagnostic_only", true)?;
        result.set_item("geometry", "none")?;
        result.set_item("integrator", self.integrator_name)?;
        result.set_item(
            "source_content_sha256",
            self.program.source_content_sha256(),
        )?;
        result.set_item("stage_columns", STAGE_COLUMNS)?;
        result.set_item("endpoint_columns", ENDPOINT_COLUMNS)?;
        result.set_item("schedule_sha256", complete.schedule_sha256)?;
        result.set_item("boundary_times_s", boundary_times)?;
        result.set_item("boundary_offsets", boundary_offsets)?;
        result.set_item("stage_offsets", complete.stage_offsets)?;
        result.set_item("stages", complete.stages)?;
        result.set_item("endpoints", complete.endpoints)?;
        py.check_signals()?;
        Ok(result.into_py(py))
    }
}

#[pyfunction]
#[pyo3(signature = (program_terms, charge_c, mass_kg, integrator))]
fn _create_cpu_time_partition_evaluator_v1(
    py: Python<'_>,
    program_terms: &Bound<'_, PyList>,
    charge_c: f64,
    mass_kg: f64,
    integrator: &str,
) -> PyResult<Py<PyCpuTimePartitionEvaluatorV1>> {
    let mass_times_c = mass_kg * crate::core::SPEED_OF_LIGHT_M_PER_S;
    if !charge_c.is_finite()
        || charge_c == 0.0
        || !mass_kg.is_finite()
        || mass_kg <= 0.0
        || !mass_times_c.is_finite()
        || mass_times_c == 0.0
    {
        return Err(invalid(
            "partition charge must be finite/nonzero and mass finite/positive",
        ));
    }
    let integrator = Integrator::from_str(integrator).map_err(to_python_error)?;
    let integrator_name = match integrator {
        Integrator::Boris => "boris",
        Integrator::HigueraCary => "higuera_cary",
    };
    let program = parse_program_terms(py, program_terms)?;
    let prepared = py
        .allow_threads(move || program.prepare())
        .map_err(to_python_error)?;
    Py::new(
        py,
        PyCpuTimePartitionEvaluatorV1 {
            program: Arc::new(prepared),
            charge_c,
            mass_kg,
            integrator,
            integrator_name,
        },
    )
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // setattr, unlike add_class/add_function, keeps these qualification-only
    // names out of the extension's __all__ and the high-level package.
    module.setattr(
        "_CpuTimePartitionEvaluatorV1",
        module
            .py()
            .get_type_bound::<PyCpuTimePartitionEvaluatorV1>(),
    )?;
    module.setattr(
        "_create_cpu_time_partition_evaluator_v1",
        wrap_pyfunction!(_create_cpu_time_partition_evaluator_v1, module)?,
    )?;
    #[cfg(feature = "cuda")]
    crate::python_time_partitions_cuda::register(module)?;
    Ok(())
}
