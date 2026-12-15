//! Cross-call prepared execution for ordered static-field program ABI v2.
//!
//! A prepared value owns immutable program storage and backend resources. It
//! never owns logical particle state: each invocation accepts and returns a
//! complete [`ParticleBatch`].

use crate::core::{
    Integrator, ParticleBatch, Precision, SimulationConfig, SimulationError, SimulationOutcome,
};
use crate::program_v2::{PreparedCpuStaticFieldProgramV2, StaticFieldProgramV2};

#[cfg(feature = "cuda")]
use crate::cuda::PreparedCudaStaticFieldProgramV2;

pub const PREPARED_STATIC_FIELD_PROGRAM_V2_CONTRACT_VERSION: u32 = 1;

enum PreparedBackend {
    Cpu(PreparedCpuStaticFieldProgramV2),
    #[cfg(feature = "cuda")]
    Cuda(PreparedCudaStaticFieldProgramV2),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreparedStaticFieldProgramV2Info {
    pub contract_version: u32,
    pub backend_used: &'static str,
    pub program_memory_location: &'static str,
    pub cross_call_state_workspace_residency: bool,
    pub descriptor_upload_count: u64,
    pub invocation_count: u64,
    pub workspace_capacity: usize,
    pub workspace_growth_count: u64,
    pub descriptor_resident_bytes: usize,
    pub device_index: Option<usize>,
    pub released: bool,
    pub release_count: u64,
}

pub(crate) struct PreparedStaticFieldProgramV2 {
    backend: PreparedBackend,
    requested_backend: String,
    invocation_count: u64,
    released: bool,
    release_count: u64,
    released_info: Option<PreparedStaticFieldProgramV2Info>,
}

impl PreparedStaticFieldProgramV2 {
    pub(crate) fn new(
        program: StaticFieldProgramV2,
        backend: &str,
        precision: Precision,
        integrator: Integrator,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        let normalized = backend.to_ascii_lowercase();
        let selected = match normalized.as_str() {
            "cpu" => PreparedBackend::Cpu(PreparedCpuStaticFieldProgramV2::new(
                program, precision, integrator,
            )?),
            "cuda" | "gpu" => {
                #[cfg(feature = "cuda")]
                {
                    PreparedBackend::Cuda(PreparedCudaStaticFieldProgramV2::new(
                        program,
                        precision,
                        integrator,
                        device_index,
                    )?)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (program, device_index);
                    return Err(SimulationError::BackendUnavailable(
                        "CUDA support was not compiled; rebuild with Cargo feature `cuda`"
                            .to_owned(),
                    ));
                }
            }
            "auto" => {
                #[cfg(feature = "cuda")]
                {
                    if crate::cuda::device_count().map_or(false, |count| count > 0) {
                        PreparedBackend::Cuda(PreparedCudaStaticFieldProgramV2::new(
                            program,
                            precision,
                            integrator,
                            device_index,
                        )?)
                    } else {
                        PreparedBackend::Cpu(PreparedCpuStaticFieldProgramV2::new(
                            program, precision, integrator,
                        )?)
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    PreparedBackend::Cpu(PreparedCpuStaticFieldProgramV2::new(
                        program, precision, integrator,
                    )?)
                }
            }
            _ => {
                return Err(SimulationError::InvalidInput(format!(
                    "unknown backend `{backend}`; expected cpu, cuda, gpu, or auto"
                )))
            }
        };
        Ok(Self {
            backend: selected,
            requested_backend: normalized,
            invocation_count: 0,
            released: false,
            release_count: 0,
            released_info: None,
        })
    }

    pub(crate) fn run(
        &mut self,
        particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<SimulationOutcome, SimulationError> {
        if self.released {
            return Err(SimulationError::BackendFailure(
                "prepared static field program v2 handle is released".to_owned(),
            ));
        }
        // Count attempted invocations, including deterministic simulation
        // failures, because they consumed this prepared execution boundary.
        self.invocation_count = self.invocation_count.checked_add(1).ok_or_else(|| {
            SimulationError::BackendFailure(
                "prepared static field program v2 invocation counter overflowed".to_owned(),
            )
        })?;
        let outcome = match &mut self.backend {
            PreparedBackend::Cpu(prepared) => prepared.run(particles, config, remainder_dt_s),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(prepared) => prepared.run(particles, config, remainder_dt_s),
        }?;
        let mut outcome = outcome;
        outcome.metadata.backend_requested = self.requested_backend.clone();
        Ok(outcome)
    }

    /// Release backend resources. Returns `true` only when the handle was
    /// already released before this call.
    pub(crate) fn release(&mut self) -> Result<bool, SimulationError> {
        if self.released {
            return Ok(true);
        }
        let last_info = self.info()?;
        let (close_result, resources_consumed) = match &mut self.backend {
            PreparedBackend::Cpu(_) => (Ok(()), true),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(prepared) => {
                let result = prepared.close();
                let consumed = prepared.is_closed();
                (result, consumed)
            }
        };
        self.finish_release_attempt(last_info, close_result, resources_consumed)
    }

    fn finish_release_attempt(
        &mut self,
        last_info: PreparedStaticFieldProgramV2Info,
        close_result: Result<(), SimulationError>,
        resources_consumed: bool,
    ) -> Result<bool, SimulationError> {
        if close_result.is_ok() || resources_consumed {
            // A destroy routine may report a cleanup error after consuming its
            // opaque handle.  Preserve that primary error, but still make the
            // Rust lifecycle terminal so information queries and a subsequent
            // idempotent release cannot become permanently stuck on a closed
            // backend handle.
            self.record_released(last_info);
        }
        close_result.map(|()| false)
    }

    fn record_released(&mut self, last_info: PreparedStaticFieldProgramV2Info) {
        self.released = true;
        self.release_count = 1;
        self.released_info = Some(PreparedStaticFieldProgramV2Info {
            released: true,
            release_count: 1,
            ..last_info
        });
    }

    pub(crate) fn info(&self) -> Result<PreparedStaticFieldProgramV2Info, SimulationError> {
        if let Some(info) = self.released_info {
            return Ok(info);
        }
        match &self.backend {
            PreparedBackend::Cpu(_) => Ok(PreparedStaticFieldProgramV2Info {
                contract_version: PREPARED_STATIC_FIELD_PROGRAM_V2_CONTRACT_VERSION,
                backend_used: "cpu",
                program_memory_location: "host",
                cross_call_state_workspace_residency: false,
                descriptor_upload_count: 0,
                invocation_count: self.invocation_count,
                workspace_capacity: 0,
                workspace_growth_count: 0,
                descriptor_resident_bytes: 0,
                device_index: None,
                released: self.released,
                release_count: self.release_count,
            }),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(prepared) => {
                let cuda_info = prepared.info()?;
                Ok(PreparedStaticFieldProgramV2Info {
                    contract_version: PREPARED_STATIC_FIELD_PROGRAM_V2_CONTRACT_VERSION,
                    backend_used: "cuda",
                    program_memory_location: "cuda_device",
                    cross_call_state_workspace_residency: true,
                    descriptor_upload_count: cuda_info.descriptor_upload_count,
                    invocation_count: self.invocation_count,
                    workspace_capacity: cuda_info.workspace_capacity,
                    workspace_growth_count: cuda_info.workspace_growth_count,
                    descriptor_resident_bytes: cuda_info.descriptor_resident_bytes,
                    device_index: Some(prepared.device().index),
                    released: self.released,
                    release_count: self.release_count,
                })
            }
        }
    }
}

impl Drop for PreparedStaticFieldProgramV2 {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
