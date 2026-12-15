//! Low-level PyO3 owner for the emission-clocked time-dependent transport.
//!
//! This is deliberately a numerical descriptor binding: it accepts an already
//! verified static v3 program or canonical phasor-map arrays.  It does not
//! attest imported-artifact provenance and it never selects a fallback backend.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList, PyModule};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use crate::core::{Integrator, ParticleBatch, SimulationConfig, SimulationError};
use crate::phasor_map::ElectricPhasorMapV1;
use crate::python::{
    native_transport_v2_events_to_python, native_transport_v2_state_name,
    native_transport_v2_status_name, parse_native_transport_apertures_v2,
    parse_native_transport_observation_planes_v2, parse_native_transport_tracking_domains_v2,
    parse_static_field_program_v3, to_python_error,
};
use crate::python_phasor_map::{f64_rows3, f64_values, parse_sign};
use crate::time_fields::{
    PlacedStaticFieldProgramV1, RigidPlacementV1, TimeDependentFieldProgramV1,
    TimeDependentFieldTermV1,
};
use crate::time_transport::{
    AbsoluteTimeLimitReasonV1, AbsoluteTrajectorySampleV1, AbsoluteTransportEventV1,
    CpuTimeDependentTransportSessionV1, TimeDependentTransportAdvanceV1,
    TimeDependentTransportDescriptorV1,
};
use crate::transport_session::NativeTransportObservationPlane;
use crate::transport_session_v2::{
    NativeTransportApertureV2, NativeTransportParticleStatusV2, NativeTransportSessionV2State,
    NativeTransportTrackingDomainV2,
};

#[cfg(feature = "cuda")]
use crate::{
    CudaTimeDependentTransportInfoV1, CudaTimeDependentTransportSessionV1,
    CudaTimeDependentTransportSnapshotV1, ElectricPhasorFieldPrecisionV1,
};

const CONTRACT_VERSION: &str = "time_dependent_transport.v1";

enum TimeTransportOwner {
    Cpu(Box<CpuTimeDependentTransportSessionV1>),
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaTimeDependentTransportSessionV1>),
}

impl TimeTransportOwner {
    fn advance(&mut self, steps: u64) -> Result<TimeDependentTransportAdvanceV1, SimulationError> {
        match self {
            Self::Cpu(owner) => owner.advance(steps),
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.advance(steps),
        }
    }

    fn state(&self) -> NativeTransportSessionV2State {
        match self {
            Self::Cpu(owner) => owner.state(),
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.state(),
        }
    }

    fn close(&mut self) -> Result<(), SimulationError> {
        match self {
            Self::Cpu(owner) => {
                owner.close();
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.close(),
        }
    }
}

#[derive(Clone)]
struct SessionContract {
    source_content_sha256: String,
    backend: &'static str,
    field_precision: &'static str,
    device_index: usize,
    maximum_relative_steps: u64,
    trajectory_stride: u64,
    particle_count: usize,
    integrator: &'static str,
}

#[pyclass(module = "tembeam_core", name = "TimeDependentTransportSessionV1")]
pub(crate) struct PyTimeDependentTransportSessionV1 {
    inner: Arc<Mutex<Option<TimeTransportOwner>>>,
    contract: SessionContract,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
}

fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn required<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| invalid(format!("{context} is missing required key `{key}`")))
}

fn exact_keys(dict: &Bound<'_, PyDict>, expected: &[&str], context: &str) -> PyResult<()> {
    if dict.len() != expected.len() {
        return Err(invalid(format!(
            "{context} requires exactly keys {expected:?}"
        )));
    }
    for (key, _) in dict.iter() {
        let key = key
            .extract::<String>()
            .map_err(|_| invalid(format!("{context} keys must be strings")))?;
        if !expected.contains(&key.as_str()) {
            return Err(invalid(format!(
                "{context} contains unsupported key `{key}`"
            )));
        }
    }
    for key in expected {
        required(dict, key, context)?;
    }
    Ok(())
}

fn string(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<String> {
    required(dict, key, context)?
        .extract::<String>()
        .map_err(|_| invalid(format!("{context}.{key} must be a string")))
}

fn scalar(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<f64> {
    let value = required(dict, key, context)?
        .extract::<f64>()
        .map_err(|_| invalid(format!("{context}.{key} must be a finite numeric scalar")))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid(format!("{context}.{key} must be finite")))
    }
}

fn vec3(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<[f64; 3]> {
    let values = f64_values(&required(dict, key, context)?, &format!("{context}.{key}"))?;
    values
        .try_into()
        .map_err(|_| invalid(format!("{context}.{key} must contain exactly 3 values")))
}

fn rotation(dict: &Bound<'_, PyDict>, key: &str, context: &str) -> PyResult<[[f64; 3]; 3]> {
    let values = f64_rows3(&required(dict, key, context)?, &format!("{context}.{key}"))?;
    values
        .try_into()
        .map_err(|_| invalid(format!("{context}.{key} must be 3-by-3")))
}

pub(crate) fn parse_program_terms(
    py: Python<'_>,
    terms: &Bound<'_, PyList>,
) -> PyResult<TimeDependentFieldProgramV1> {
    if terms.is_empty() {
        return Err(invalid("program_terms requires at least one term"));
    }
    let mut parsed = Vec::with_capacity(terms.len());
    for (index, item) in terms.iter().enumerate() {
        let context = format!("program_terms[{index}]");
        let term = item
            .downcast::<PyDict>()
            .map_err(|_| invalid(format!("{context} must be a dict")))?;
        let kind = string(term, "type", &context)?;
        match kind.as_str() {
            "static" => {
                exact_keys(
                    term,
                    &[
                        "type",
                        "program",
                        "rotation_local_to_global",
                        "translation_global_m",
                    ],
                    &context,
                )?;
                let program_value = required(term, "program", &context)?;
                let program = program_value.downcast::<PyDict>().map_err(|_| {
                    invalid(format!(
                        "{context}.program must be a verified static field program v3 dict"
                    ))
                })?;
                let program = parse_static_field_program_v3(py, program)?.program;
                parsed.push(TimeDependentFieldTermV1::Static(
                    PlacedStaticFieldProgramV1 {
                        program,
                        placement: RigidPlacementV1 {
                            rotation_local_to_global: rotation(
                                term,
                                "rotation_local_to_global",
                                &context,
                            )?,
                            translation_global_m: vec3(term, "translation_global_m", &context)?,
                        },
                    },
                ));
            }
            "electric_phasor_map" => {
                exact_keys(
                    term,
                    &[
                        "type",
                        "x_m",
                        "y_m",
                        "z_m",
                        "real_electric_v_per_m",
                        "imag_electric_v_per_m",
                        "rotation_local_to_global",
                        "translation_global_m",
                        "frequency_hz",
                        "phase_reference_rad",
                        "reference_time_s",
                        "phasor_sign",
                    ],
                    &context,
                )?;
                parsed.push(TimeDependentFieldTermV1::ElectricPhasorMap(
                    ElectricPhasorMapV1 {
                        x_local_m: f64_values(
                            &required(term, "x_m", &context)?,
                            &format!("{context}.x_m"),
                        )?,
                        y_local_m: f64_values(
                            &required(term, "y_m", &context)?,
                            &format!("{context}.y_m"),
                        )?,
                        z_local_m: f64_values(
                            &required(term, "z_m", &context)?,
                            &format!("{context}.z_m"),
                        )?,
                        electric_real_global_v_per_m_peak: f64_rows3(
                            &required(term, "real_electric_v_per_m", &context)?,
                            &format!("{context}.real_electric_v_per_m"),
                        )?,
                        electric_imag_global_v_per_m_peak: f64_rows3(
                            &required(term, "imag_electric_v_per_m", &context)?,
                            &format!("{context}.imag_electric_v_per_m"),
                        )?,
                        rotation_local_to_global: rotation(
                            term,
                            "rotation_local_to_global",
                            &context,
                        )?,
                        translation_global_m: vec3(term, "translation_global_m", &context)?,
                        frequency_hz: scalar(term, "frequency_hz", &context)?,
                        phase_at_reference_rad: scalar(term, "phase_reference_rad", &context)?,
                        reference_time_s: scalar(term, "reference_time_s", &context)?,
                        phasor_sign: parse_sign(&string(term, "phasor_sign", &context)?)?,
                    },
                ));
            }
            _ => {
                return Err(invalid(format!(
                    "{context}.type must be `static` or `electric_phasor_map`"
                )))
            }
        }
    }
    Ok(TimeDependentFieldProgramV1::new(parsed))
}

fn cpu_snapshot(
    owner: &CpuTimeDependentTransportSessionV1,
) -> Result<SessionSnapshot, SimulationError> {
    Ok(SessionSnapshot {
        particles: owner.particles()?.clone(),
        times_s: owner.times_s()?.to_vec(),
        statuses: owner.statuses()?.to_vec(),
        electric_work_j: owner.electric_work_j()?.to_vec(),
        events: owner.events().to_vec(),
        trajectories: owner.trajectories().to_vec(),
    })
}

#[cfg(feature = "cuda")]
fn cuda_snapshot(snapshot: CudaTimeDependentTransportSnapshotV1) -> SessionSnapshot {
    SessionSnapshot {
        particles: snapshot.particles,
        times_s: snapshot.times_s,
        statuses: snapshot.statuses,
        electric_work_j: snapshot.electric_work_j,
        events: snapshot.events,
        trajectories: snapshot.trajectories,
    }
}

struct SessionSnapshot {
    particles: ParticleBatch,
    times_s: Vec<f64>,
    statuses: Vec<NativeTransportParticleStatusV2>,
    electric_work_j: Vec<f64>,
    events: Vec<AbsoluteTransportEventV1>,
    trajectories: Vec<Vec<AbsoluteTrajectorySampleV1>>,
}

#[allow(clippy::too_many_arguments)]
fn snapshot_to_python(
    py: Python<'_>,
    snapshot: SessionSnapshot,
    planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    domains: &[NativeTransportTrackingDomainV2],
    state: NativeTransportSessionV2State,
    advanced_steps: u64,
    particle_steps: u128,
) -> PyResult<PyObject> {
    let result = PyDict::new_bound(py);
    result.set_item("positions_m", snapshot.particles.positions_aos())?;
    result.set_item("momenta_kg_m_per_s", snapshot.particles.momenta_aos())?;
    result.set_item("times_s", snapshot.times_s)?;
    result.set_item(
        "statuses",
        snapshot
            .statuses
            .iter()
            .map(|v| native_transport_v2_status_name(*v))
            .collect::<Vec<_>>(),
    )?;
    result.set_item("electric_work_j", snapshot.electric_work_j)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item("advanced_steps", advanced_steps)?;
    result.set_item("particle_steps", particle_steps)?;
    let base_events = snapshot
        .events
        .iter()
        .map(|value| value.event.clone())
        .collect::<Vec<_>>();
    let events =
        native_transport_v2_events_to_python(py, &base_events, planes, apertures, domains)?;
    for (index, wrapped) in snapshot.events.iter().enumerate() {
        let item_value = events.get_item(index)?;
        let item = item_value.downcast::<PyDict>()?;
        if let Some(reason) = wrapped.time_limit_reason {
            item.set_item(
                "time_limit_reason",
                match reason {
                    AbsoluteTimeLimitReasonV1::AbsoluteStop => "absolute_stop",
                    AbsoluteTimeLimitReasonV1::MaximumRelativeSteps => "maximum_relative_steps",
                },
            )?;
        }
        if let Some(momentum) = item.get_item("momentum_kg_m_s")? {
            item.set_item("momentum_kg_m_per_s", momentum)?;
        }
    }
    result.set_item("events", events)?;
    let traces = PyList::empty_bound(py);
    for (particle_index, samples) in snapshot.trajectories.into_iter().enumerate() {
        let trace = PyDict::new_bound(py);
        trace.set_item("particle_index", particle_index)?;
        trace.set_item(
            "completed_steps",
            samples
                .iter()
                .map(|v| v.completed_steps)
                .collect::<Vec<_>>(),
        )?;
        trace.set_item(
            "times_s",
            samples.iter().map(|v| v.time_s).collect::<Vec<_>>(),
        )?;
        trace.set_item(
            "positions_m",
            samples.iter().map(|v| v.position_m).collect::<Vec<_>>(),
        )?;
        trace.set_item(
            "momenta_kg_m_per_s",
            samples
                .iter()
                .map(|v| v.momentum_kg_m_s)
                .collect::<Vec<_>>(),
        )?;
        traces.append(trace)?;
    }
    result.set_item("trajectories", traces)?;
    Ok(result.into_py(py))
}

type CpuInfo = (
    NativeTransportSessionV2State,
    u64,
    u128,
    usize,
    usize,
    usize,
    usize,
    usize,
);

fn cpu_info(owner: &CpuTimeDependentTransportSessionV1) -> Result<CpuInfo, SimulationError> {
    let statuses = owner.statuses()?;
    Ok((
        owner.state(),
        owner.advanced_steps(),
        owner.particle_steps(),
        owner.events().len(),
        statuses
            .iter()
            .filter(|value| **value == NativeTransportParticleStatusV2::Active)
            .count(),
        statuses
            .iter()
            .filter(|value| **value == NativeTransportParticleStatusV2::ApertureAbsorbed)
            .count(),
        statuses
            .iter()
            .filter(|value| **value == NativeTransportParticleStatusV2::DomainExited)
            .count(),
        statuses
            .iter()
            .filter(|value| **value == NativeTransportParticleStatusV2::TimeLimit)
            .count(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn base_info_to_python<'py>(
    py: Python<'py>,
    contract: &SessionContract,
    state: NativeTransportSessionV2State,
    advanced_steps: u64,
    particle_steps: u128,
    event_count: usize,
    active: usize,
    absorbed: usize,
    exited: usize,
    limited: usize,
    closed: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("contract_version", CONTRACT_VERSION)?;
    result.set_item("source_content_sha256", &contract.source_content_sha256)?;
    result.set_item("backend", contract.backend)?;
    result.set_item("backend_used", contract.backend)?;
    result.set_item("field_precision", contract.field_precision)?;
    result.set_item("state_precision", "float64")?;
    result.set_item("coordinate_precision", "float64")?;
    result.set_item("phase_precision", "float64")?;
    result.set_item("device_index", contract.device_index)?;
    result.set_item("integrator", contract.integrator)?;
    result.set_item("state", native_transport_v2_state_name(state))?;
    result.set_item("closed", closed)?;
    result.set_item(
        "completed",
        state == NativeTransportSessionV2State::Completed,
    )?;
    result.set_item("particle_count", contract.particle_count)?;
    result.set_item("active_particle_count", active)?;
    result.set_item("aperture_absorbed_particle_count", absorbed)?;
    result.set_item("domain_exited_particle_count", exited)?;
    result.set_item("time_limit_particle_count", limited)?;
    result.set_item("advanced_steps", advanced_steps)?;
    result.set_item("maximum_relative_steps", contract.maximum_relative_steps)?;
    result.set_item("particle_steps", particle_steps)?;
    result.set_item("event_count", event_count)?;
    result.set_item("trajectory_stride", contract.trajectory_stride)?;
    result.set_item("trajectory_execution", true)?;
    Ok(result)
}

#[pymethods]
impl PyTimeDependentTransportSessionV1 {
    fn advance(&self, py: Python<'_>, steps: u64) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let (advance, state) = py
            .allow_threads(move || {
                let mut owner = inner.lock().map_err(|_| {
                    SimulationError::BackendFailure(
                        "time-dependent transport mutex was poisoned".to_owned(),
                    )
                })?;
                let owner = owner.as_mut().ok_or_else(|| {
                    SimulationError::InvalidInput(
                        "time-dependent transport session is closed".to_owned(),
                    )
                })?;
                let advance = owner.advance(steps)?;
                Ok::<_, SimulationError>((advance, owner.state()))
            })
            .map_err(to_python_error)?;
        let result = PyDict::new_bound(py);
        result.set_item("requested_steps", steps)?;
        result.set_item("advanced_steps", advance.advanced_steps)?;
        result.set_item("particle_steps", advance.particle_steps)?;
        result.set_item("events_added", advance.events_added)?;
        result.set_item("active_particle_count", advance.active_particle_count)?;
        result.set_item("completed", advance.completed)?;
        result.set_item("state", native_transport_v2_state_name(state))?;
        Ok(result.into_py(py))
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let (snapshot, state, advanced_steps, particle_steps) = py
            .allow_threads(move || {
                let mut owner = inner.lock().map_err(|_| {
                    SimulationError::BackendFailure(
                        "time-dependent transport mutex was poisoned".to_owned(),
                    )
                })?;
                match owner.as_mut().ok_or_else(|| {
                    SimulationError::InvalidInput(
                        "time-dependent transport session is closed".to_owned(),
                    )
                })? {
                    TimeTransportOwner::Cpu(cpu) => {
                        let snapshot = cpu_snapshot(cpu)?;
                        Ok::<_, SimulationError>((
                            snapshot,
                            cpu.state(),
                            cpu.advanced_steps(),
                            cpu.particle_steps(),
                        ))
                    }
                    #[cfg(feature = "cuda")]
                    TimeTransportOwner::Cuda(cuda) => {
                        let snapshot = cuda_snapshot(cuda.snapshot()?);
                        let info = cuda.info()?;
                        Ok((
                            snapshot,
                            info.state,
                            info.advanced_steps,
                            info.particle_steps,
                        ))
                    }
                }
            })
            .map_err(to_python_error)?;
        snapshot_to_python(
            py,
            snapshot,
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
            state,
            advanced_steps,
            particle_steps,
        )
    }

    fn info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let info = py
            .allow_threads(move || {
                let mut owner = inner.lock().map_err(|_| {
                    SimulationError::BackendFailure(
                        "time-dependent transport mutex was poisoned".to_owned(),
                    )
                })?;
                match owner.as_mut() {
                    None => Ok::<_, SimulationError>(TimeInfo::Closed),
                    Some(TimeTransportOwner::Cpu(cpu)) => cpu_info(cpu).map(TimeInfo::Cpu),
                    #[cfg(feature = "cuda")]
                    Some(TimeTransportOwner::Cuda(cuda)) => cuda.info().map(TimeInfo::Cuda),
                }
            })
            .map_err(to_python_error)?;
        match info {
            TimeInfo::Closed => Ok(base_info_to_python(
                py,
                &self.contract,
                NativeTransportSessionV2State::Closed,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                true,
            )?
            .into_py(py)),
            TimeInfo::Cpu((
                state,
                advanced,
                particle_steps,
                events,
                active,
                absorbed,
                exited,
                limited,
            )) => {
                let result = base_info_to_python(
                    py,
                    &self.contract,
                    state,
                    advanced,
                    particle_steps,
                    events,
                    active,
                    absorbed,
                    exited,
                    limited,
                    false,
                )?;
                result.set_item("state_upload_count", 0)?;
                result.set_item("state_download_count", 0)?;
                result.set_item("kernel_launch_count", 0)?;
                result.set_item("resident_state_bytes", 0)?;
                Ok(result.into_py(py))
            }
            #[cfg(feature = "cuda")]
            TimeInfo::Cuda(info) => cuda_info_to_python(py, &self.contract, info),
        }
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let inner = self.inner.clone();
        py.allow_threads(move || {
            let mut owner = inner.lock().map_err(|_| {
                SimulationError::BackendFailure(
                    "time-dependent transport mutex was poisoned".to_owned(),
                )
            })?;
            // Take before closing: a CUDA release error must not leave a callable owner.
            if let Some(mut owner_value) = owner.take() {
                owner_value.close()?;
            }
            Ok::<(), SimulationError>(())
        })
        .map_err(to_python_error)
    }
}

enum TimeInfo {
    Closed,
    Cpu(CpuInfo),
    #[cfg(feature = "cuda")]
    Cuda(CudaTimeDependentTransportInfoV1),
}

#[cfg(feature = "cuda")]
fn cuda_info_to_python(
    py: Python<'_>,
    contract: &SessionContract,
    info: CudaTimeDependentTransportInfoV1,
) -> PyResult<PyObject> {
    let result = base_info_to_python(
        py,
        contract,
        info.state,
        info.advanced_steps,
        info.particle_steps,
        info.event_count,
        info.active_particle_count,
        info.aperture_absorbed_particle_count,
        info.domain_exited_particle_count,
        info.time_limit_particle_count,
        false,
    )?;
    result.set_item(
        "resident_field_binding_bytes",
        info.resident_field_binding_bytes,
    )?;
    result.set_item("resident_state_bytes", info.resident_state_bytes)?;
    result.set_item("descriptor_upload_count", info.descriptor_upload_count)?;
    result.set_item("state_upload_count", info.state_upload_count)?;
    result.set_item("state_download_count", info.state_download_count)?;
    result.set_item("advance_call_count", info.advance_call_count)?;
    result.set_item("kernel_launch_count", info.kernel_launch_count)?;
    result.set_item("event_download_count", info.event_download_count)?;
    result.set_item("trace_download_count", info.trace_download_count)?;
    result.set_item("trace_count", info.trace_count)?;
    result.set_item("phasor_map_count", info.phasor_map_infos.len())?;
    result.set_item(
        "phasor_field_precision",
        match info.phasor_field_precision {
            ElectricPhasorFieldPrecisionV1::Float32 => "float32",
            ElectricPhasorFieldPrecisionV1::Float64 => "float64",
        },
    )?;
    Ok(result.into_py(py))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    *, program_terms, positions_m, momenta_kg_m_per_s, emission_times_s, charge_c, mass_kg,
    dt_s, max_steps, absolute_stop_time_s = None, integrator = "higuera_cary",
    observation_planes = None, apertures = None, tracking_domains = None, trajectory_stride = 1,
    backend = "cpu", field_precision = "float64", device_index = 0
))]
fn create_time_dependent_transport_session_v1(
    py: Python<'_>,
    program_terms: &Bound<'_, PyList>,
    positions_m: &Bound<'_, PyAny>,
    momenta_kg_m_per_s: &Bound<'_, PyAny>,
    emission_times_s: &Bound<'_, PyAny>,
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    max_steps: u64,
    absolute_stop_time_s: Option<f64>,
    integrator: &str,
    observation_planes: Option<&Bound<'_, PyList>>,
    apertures: Option<&Bound<'_, PyList>>,
    tracking_domains: Option<&Bound<'_, PyList>>,
    trajectory_stride: u64,
    backend: &str,
    field_precision: &str,
    device_index: usize,
) -> PyResult<Py<PyTimeDependentTransportSessionV1>> {
    if !charge_c.is_finite()
        || !mass_kg.is_finite()
        || !dt_s.is_finite()
        || absolute_stop_time_s.is_some_and(|value| !value.is_finite())
    {
        return Err(invalid(
            "charge_c, mass_kg, dt_s, and absolute_stop_time_s must be finite",
        ));
    }
    if trajectory_stride == 0 {
        return Err(invalid("trajectory_stride must be positive"));
    }
    let positions = f64_rows3(positions_m, "positions_m")?;
    let momenta = f64_rows3(momenta_kg_m_per_s, "momenta_kg_m_per_s")?;
    let emission_times_s = f64_values(emission_times_s, "emission_times_s")?;
    if positions.len() != momenta.len() || positions.len() != emission_times_s.len() {
        return Err(invalid(
            "positions_m, momenta_kg_m_per_s, and emission_times_s must have equal lengths",
        ));
    }
    let program = parse_program_terms(py, program_terms)?;
    let source_content_sha256 = program.source_content_sha256().map_err(to_python_error)?;
    let observation_planes = parse_native_transport_observation_planes_v2(observation_planes, 1)?;
    let apertures = parse_native_transport_apertures_v2(apertures)?;
    let tracking_domains = parse_native_transport_tracking_domains_v2(tracking_domains)?;
    let particles = ParticleBatch::from_aos(&positions, &momenta).map_err(to_python_error)?;
    let integrator = Integrator::from_str(integrator).map_err(to_python_error)?;
    let integrator_name = match integrator {
        Integrator::Boris => "boris",
        Integrator::HigueraCary => "higuera_cary",
    };
    let mut descriptor = TimeDependentTransportDescriptorV1 {
        program,
        particles,
        emission_times_s,
        config: SimulationConfig {
            charge_c,
            mass_kg,
            dt_s,
            steps: max_steps,
        },
        absolute_stop_time_s,
        integrator,
        observation_planes,
        apertures,
        tracking_domains,
        trajectory_stride,
    };
    // The transport indexes geometry after this canonical sort, so the Python
    // frames used to format events must be cloned only after canonicalization.
    descriptor.canonicalize().map_err(to_python_error)?;
    let observation_planes = descriptor.observation_planes.clone();
    let apertures = descriptor.apertures.clone();
    let tracking_domains = descriptor.tracking_domains.clone();
    let backend = backend.to_ascii_lowercase();
    let (owner, backend_used, selected_precision) = match backend.as_str() {
        "cpu" => {
            if field_precision != "float64" { return Err(invalid("time-dependent transport CPU backend requires field_precision `float64`")); }
            if device_index != 0 { return Err(invalid("time-dependent transport CPU backend requires device_index=0")); }
            let owner = py.allow_threads(move || CpuTimeDependentTransportSessionV1::new(descriptor)).map_err(to_python_error)?;
            (TimeTransportOwner::Cpu(Box::new(owner)), "cpu", "float64")
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let (precision, selected_precision) = match field_precision {
                    "float32" => (ElectricPhasorFieldPrecisionV1::Float32, "float32"),
                    "float64" => (ElectricPhasorFieldPrecisionV1::Float64, "float64"),
                    _ => return Err(invalid("time-dependent transport CUDA field_precision must be `float32` or `float64`")),
                };
                let owner = py.allow_threads(move || CudaTimeDependentTransportSessionV1::new(descriptor, precision, device_index)).map_err(to_python_error)?;
                (TimeTransportOwner::Cuda(Box::new(owner)), "cuda", selected_precision)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = descriptor;
                return Err(pyo3::exceptions::PyRuntimeError::new_err("CUDA time transport support was not compiled; rebuild with Cargo feature `cuda`"));
            }
        }
        "auto" | "gpu" => return Err(invalid("time-dependent transport backend must be explicit `cpu` or `cuda`; auto and gpu aliases are unsupported")),
        _ => return Err(invalid(format!("unknown time-dependent transport backend `{backend}`; expected `cpu` or `cuda`"))),
    };
    Py::new(
        py,
        PyTimeDependentTransportSessionV1 {
            inner: Arc::new(Mutex::new(Some(owner))),
            contract: SessionContract {
                source_content_sha256,
                backend: backend_used,
                field_precision: selected_precision,
                device_index,
                maximum_relative_steps: max_steps,
                trajectory_stride,
                particle_count: positions.len(),
                integrator: integrator_name,
            },
            observation_planes,
            apertures,
            tracking_domains,
        },
    )
}

/// Private numerical qualification owner; not a preview solver or adaptive route.
#[pyclass(module = "tembeam_core", name = "_CpuTimeStepTrialEvaluatorV1")]
struct PyCpuTimeStepTrialEvaluatorV1 {
    program: Arc<crate::PreparedCpuTimeDependentFieldProgramV1>,
    charge_c: f64,
    mass_kg: f64,
    integrator: Integrator,
    integrator_name: &'static str,
}

const TRIAL_STAGE_COLUMNS: [&str; 26] = [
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

fn trial_stage_row(stage: &crate::TimeDependentStepStageV1) -> [f64; 26] {
    let mut row = [0.0; 26];
    row[..4].copy_from_slice(&[
        stage.start_time_s,
        stage.end_time_s,
        stage.midpoint_time_s,
        stage.dt_s,
    ]);
    for (offset, vector) in [
        (4, stage.before_position_m),
        (7, stage.before_momentum_kg_m_per_s),
        (10, stage.predicted_midpoint_m),
        (13, stage.electric_v_per_m),
        (16, stage.magnetic_t),
        (19, stage.after_position_m),
        (22, stage.after_momentum_kg_m_per_s),
    ] {
        row[offset..offset + 3].copy_from_slice(&vector);
    }
    row[25] = stage.electric_work_j;
    row
}

#[pymethods]
impl PyCpuTimeStepTrialEvaluatorV1 {
    #[pyo3(signature = (positions_m, momenta_kg_m_per_s, start_times_s, end_times_s))]
    fn evaluate(
        &self,
        py: Python<'_>,
        positions_m: &Bound<'_, PyAny>,
        momenta_kg_m_per_s: &Bound<'_, PyAny>,
        start_times_s: &Bound<'_, PyAny>,
        end_times_s: &Bound<'_, PyAny>,
    ) -> PyResult<PyObject> {
        let positions = f64_rows3(positions_m, "positions_m")?;
        let momenta = f64_rows3(momenta_kg_m_per_s, "momenta_kg_m_per_s")?;
        let starts = f64_values(start_times_s, "start_times_s")?;
        let ends = f64_values(end_times_s, "end_times_s")?;
        let count = positions.len();
        if count == 0 || momenta.len() != count || starts.len() != count || ends.len() != count {
            return Err(invalid(
                "step trials require non-empty equal-length positions, momenta, start/end times",
            ));
        }
        let program = Arc::clone(&self.program);
        let charge_c = self.charge_c;
        let mass_kg = self.mass_kg;
        let integrator = self.integrator;
        // Compute the complete batch before making any Python result observable.
        // This immutable owner has no committed particle state to mutate.
        let (stages, endpoints) = py
            .allow_threads(move || {
                let mut stages = Vec::<[[f64; 26]; 7]>::new();
                let mut endpoints = Vec::<[[f64; 7]; 3]>::new();
                stages.try_reserve(count).map_err(|error| {
                    SimulationError::BackendFailure(format!(
                        "cannot allocate diagnostic trial stages: {error}"
                    ))
                })?;
                endpoints.try_reserve(count).map_err(|error| {
                    SimulationError::BackendFailure(format!(
                        "cannot allocate diagnostic trial endpoints: {error}"
                    ))
                })?;
                for index in 0..count {
                    let trial = crate::diagnose_time_dependent_step_f64(
                        &program,
                        positions[index],
                        momenta[index],
                        charge_c,
                        mass_kg,
                        starts[index],
                        ends[index],
                        integrator,
                    )?;
                    stages.push(trial.stages.map(|stage| trial_stage_row(&stage)));
                    endpoints.push(trial.endpoints.map(|endpoint| {
                        [
                            endpoint.position_m[0],
                            endpoint.position_m[1],
                            endpoint.position_m[2],
                            endpoint.momentum_kg_m_per_s[0],
                            endpoint.momentum_kg_m_per_s[1],
                            endpoint.momentum_kg_m_per_s[2],
                            endpoint.electric_work_j,
                        ]
                    }));
                }
                Ok::<_, SimulationError>((stages, endpoints))
            })
            .map_err(to_python_error)?;
        let result = PyDict::new_bound(py);
        result.set_item("schema", "tembeam.native_cpu_step_trials.v1")?;
        result.set_item("backend", "cpu")?;
        result.set_item("field_precision", "float64")?;
        result.set_item("diagnostic_only", true)?;
        result.set_item("geometry", "none")?;
        result.set_item("integrator", self.integrator_name)?;
        result.set_item(
            "source_content_sha256",
            self.program.source_content_sha256(),
        )?;
        result.set_item("stage_columns", TRIAL_STAGE_COLUMNS)?;
        result.set_item(
            "stage_paths",
            [
                "full",
                "half_1",
                "half_2",
                "quarter_1",
                "quarter_2",
                "quarter_3",
                "quarter_4",
            ],
        )?;
        result.set_item(
            "endpoint_columns",
            [
                "x_m",
                "y_m",
                "z_m",
                "px_kg_m_s",
                "py_kg_m_s",
                "pz_kg_m_s",
                "electric_work_j",
            ],
        )?;
        result.set_item("endpoint_paths", ["full", "two_halves", "four_quarters"])?;
        result.set_item("stages", stages)?;
        result.set_item("endpoints", endpoints)?;
        Ok(result.into_py(py))
    }
}

#[pyfunction]
#[pyo3(signature = (program_terms, charge_c, mass_kg, integrator))]
fn _create_cpu_time_step_trial_evaluator_v1(
    py: Python<'_>,
    program_terms: &Bound<'_, PyList>,
    charge_c: f64,
    mass_kg: f64,
    integrator: &str,
) -> PyResult<Py<PyCpuTimeStepTrialEvaluatorV1>> {
    let mass_times_c = mass_kg * crate::core::SPEED_OF_LIGHT_M_PER_S;
    if !charge_c.is_finite()
        || charge_c == 0.0
        || !mass_kg.is_finite()
        || mass_kg <= 0.0
        || !mass_times_c.is_finite()
        || mass_times_c == 0.0
    {
        return Err(invalid(
            "step-trial charge must be finite/nonzero and mass finite/positive",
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
        PyCpuTimeStepTrialEvaluatorV1 {
            program: Arc::new(prepared),
            charge_c,
            mass_kg,
            integrator,
            integrator_name,
        },
    )
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTimeDependentTransportSessionV1>()?;
    module.add_function(wrap_pyfunction!(
        create_time_dependent_transport_session_v1,
        module
    )?)?;
    // Underscore names intentionally stay out of the package star import and
    // production capability inventory. Qualification tools import the extension
    // explicitly; no high-level solver can mistake this for adaptive transport.
    // PyO3 add_class/add_function append even underscore names to __all__.
    // setattr registers these qualification objects without public exports.
    module.setattr(
        "_CpuTimeStepTrialEvaluatorV1",
        module
            .py()
            .get_type_bound::<PyCpuTimeStepTrialEvaluatorV1>(),
    )?;
    module.setattr(
        "_create_cpu_time_step_trial_evaluator_v1",
        wrap_pyfunction!(_create_cpu_time_step_trial_evaluator_v1, module)?,
    )?;
    crate::python_time_partitions::register(module)?;
    Ok(())
}
