//! Private GPU partition qualification, never accepted resident transport.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList, PyModule};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use crate::core::{Integrator, SimulationError, SPEED_OF_LIGHT_M_PER_S};
use crate::python::to_python_error;
use crate::python_time_partitions::{boundaries, offsets, rows3, ENDPOINT_COLUMNS, STAGE_COLUMNS};
use crate::python_time_transport::parse_program_terms;
use crate::time_partitions_cuda::PreparedCudaTimePartitionEvaluatorV1;

#[pyclass(module = "tembeam_core", name = "_CudaTimePartitionEvaluatorV1")]
struct PyCudaTimePartitionEvaluatorV1 {
    owner: Arc<Mutex<PreparedCudaTimePartitionEvaluatorV1>>,
    charge_c: f64,
    mass_kg: f64,
    integrator_name: &'static str,
    source_content_sha256: String,
    device_index: usize,
}

fn poisoned() -> SimulationError {
    SimulationError::BackendFailure("CUDA partition owner lock is poisoned".into())
}

#[pymethods]
impl PyCudaTimePartitionEvaluatorV1 {
    #[pyo3(signature = (positions_m, momenta_kg_m_per_s, boundary_times_s, boundary_offsets))]
    fn evaluate(
        &self,
        py: Python<'_>,
        positions_m: &Bound<'_, PyAny>,
        momenta_kg_m_per_s: &Bound<'_, PyAny>,
        boundary_times_s: &Bound<'_, PyAny>,
        boundary_offsets: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        // Shared CPU/GPU conversion rules, all copies made before releasing GIL.
        let positions = rows3(positions_m, "positions_m")?;
        let momenta = rows3(momenta_kg_m_per_s, "momenta_kg_m_per_s")?;
        if positions.is_empty() || positions.len() != momenta.len() {
            return Err(PyValueError::new_err(
                "partition positions and momenta must be nonempty equal-length N-by-3 arrays",
            ));
        }
        let boundary_times = boundaries(boundary_times_s)?;
        let boundary_offsets = offsets(boundary_offsets)?;
        let owner = Arc::clone(&self.owner);
        let charge_c = self.charge_c;
        let mass_kg = self.mass_kg;
        py.check_signals()?;
        let (complete, boundary_times, boundary_offsets, telemetry) = py
            .allow_threads(move || {
                // Drop the lock before reacquiring GIL: concurrent calls serialize
                // device ownership, but never hold GIL while waiting on each other.
                let mut prepared = owner.lock().map_err(|_| poisoned())?;
                let complete = prepared.evaluate(
                    &positions,
                    &momenta,
                    charge_c,
                    mass_kg,
                    &boundary_times,
                    &boundary_offsets,
                )?;
                let telemetry = prepared.last_successful_telemetry().ok_or_else(|| {
                    SimulationError::BackendFailure(
                        "successful CUDA partition call omitted launch telemetry".into(),
                    )
                })?;
                Ok::<_, SimulationError>((complete, boundary_times, boundary_offsets, telemetry))
            })
            .map_err(to_python_error)?;
        // Publication safe points; no claim of prompt per-stage cancellation.
        py.check_signals()?;
        let result = PyDict::new_bound(py);
        result.set_item("schema", "tembeam.native_cuda_time_partitions.v1")?;
        result.set_item("backend", "gpu")?;
        result.set_item("device_index", self.device_index)?;
        result.set_item("field_precision", "float64")?;
        result.set_item("state_precision", "float64")?;
        result.set_item("diagnostic_only", true)?;
        result.set_item("geometry", "none")?;
        result.set_item("integrator", self.integrator_name)?;
        result.set_item("source_content_sha256", &self.source_content_sha256)?;
        result.set_item("stage_columns", STAGE_COLUMNS)?;
        result.set_item("endpoint_columns", ENDPOINT_COLUMNS)?;
        result.set_item("schedule_sha256", complete.schedule_sha256)?;
        result.set_item("boundary_times_s", boundary_times)?;
        result.set_item("boundary_offsets", boundary_offsets)?;
        result.set_item("stage_offsets", complete.stage_offsets)?;
        result.set_item("stages", complete.stages)?;
        result.set_item("endpoints", complete.endpoints)?;
        let launch = PyDict::new_bound(py);
        launch.set_item("grid_blocks", telemetry.grid_blocks)?;
        launch.set_item("threads_per_block", telemetry.threads_per_block)?;
        result.set_item("cuda_launch", launch)?;
        py.check_signals()?;
        Ok(result.into_py(py))
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let owner = Arc::clone(&self.owner);
        py.allow_threads(move || {
            let mut prepared = owner.lock().map_err(|_| poisoned())?;
            prepared.close()
        })
        .map_err(to_python_error)
    }
}

#[pyfunction]
#[pyo3(signature = (program_terms, charge_c, mass_kg, integrator, device_index=0))]
fn _create_cuda_time_partition_evaluator_v1(
    py: Python<'_>,
    program_terms: &Bound<'_, PyList>,
    charge_c: f64,
    mass_kg: f64,
    integrator: &str,
    device_index: usize,
) -> PyResult<Py<PyCudaTimePartitionEvaluatorV1>> {
    let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    if !charge_c.is_finite()
        || charge_c == 0.0
        || !mass_kg.is_finite()
        || mass_kg <= 0.0
        || !mass_times_c.is_finite()
        || mass_times_c == 0.0
    {
        return Err(PyValueError::new_err(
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
        .allow_threads(move || {
            PreparedCudaTimePartitionEvaluatorV1::new(program, integrator, device_index)
        })
        .map_err(to_python_error)?;
    let source_content_sha256 = prepared.source_content_sha256().to_owned();
    let device_index = prepared.device_index();
    Py::new(
        py,
        PyCudaTimePartitionEvaluatorV1 {
            owner: Arc::new(Mutex::new(prepared)),
            charge_c,
            mass_kg,
            integrator_name,
            source_content_sha256,
            device_index,
        },
    )
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Qualification-only names stay outside extension/package __all__.
    module.setattr(
        "_CudaTimePartitionEvaluatorV1",
        module
            .py()
            .get_type_bound::<PyCudaTimePartitionEvaluatorV1>(),
    )?;
    module.setattr(
        "_create_cuda_time_partition_evaluator_v1",
        wrap_pyfunction!(_create_cuda_time_partition_evaluator_v1, module)?,
    )?;
    Ok(())
}
