//! Native simulation kernels for tembeam.
//!
//! The reference backend uses SI units and `f64` throughout. Reduced precision
//! is available only through explicit precision-selecting entry points;
//! backend selection never silently changes precision.

mod collective;
mod collective_guard;
mod collective_static;
mod core;
mod emission_clock;
mod map;
mod phasor_map;
mod pic_mesh;
mod pic_runner;
mod prepared_v2;
mod program;
mod program_v2;
mod program_v3;
mod sha256;
mod time_fields;
mod time_partitions;
mod time_step_trials;
mod time_transport;
mod transport_session;
mod transport_session_v2;
mod weighted_collective;

pub use crate::emission_clock::{EmissionClockV1, EmissionIntervalV1};
pub use crate::time_fields::{
    advance_time_dependent_particle_f64, PlacedStaticFieldProgramV1,
    PreparedCpuTimeDependentFieldProgramV1, RigidPlacementV1, TimeDependentFieldProgramV1,
    TimeDependentFieldTermV1, TimeDependentStepV1,
};
pub use crate::time_step_trials::{
    diagnose_time_dependent_partition_f64, diagnose_time_dependent_step_f64,
    TimeDependentPartitionTrialV1, TimeDependentStepStageV1, TimeDependentStepTrialV1,
};
pub use crate::time_transport::{
    AbsoluteTimeLimitReasonV1, AbsoluteTrajectorySampleV1, AbsoluteTransportEventV1,
    CpuTimeDependentTransportSessionV1, TimeDependentTransportAdvanceV1,
    TimeDependentTransportDescriptorV1,
};

#[cfg(feature = "cuda")]
mod collective_cuda;
#[cfg(feature = "cuda")]
mod collective_static_cuda;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod phasor_map_cuda;
#[cfg(feature = "cuda")]
mod time_partitions_cuda;
#[cfg(feature = "cuda")]
mod time_transport_cuda;
#[cfg(feature = "cuda")]
mod weighted_collective_cuda;

#[cfg(feature = "cuda")]
pub use crate::collective_cuda::{run_direct_coulomb_cuda_v1, run_direct_coulomb_cuda_v2};
#[cfg(feature = "cuda")]
pub use crate::collective_static_cuda::run_direct_coulomb_static_program_cuda_v1;
#[cfg(feature = "cuda")]
pub use crate::cuda::{
    DirectCoulombStaticCudaInfoV1, PreparedCudaStaticFieldProgramV3,
    PreparedCudaStaticProgramV3Info, ResidentCudaStaticProgramV3Info,
};
pub use crate::phasor_map::{
    ElectricPhasorMapV1, ElectricPhasorSignV1, PreparedElectricPhasorMapV1,
};
#[cfg(feature = "cuda")]
pub use crate::phasor_map_cuda::{
    ElectricPhasorFieldPrecisionV1, ElectricPhasorMapCudaInfoV1, PreparedCudaElectricPhasorMapV1,
};
#[cfg(feature = "cuda")]
pub use crate::time_transport_cuda::{
    CudaTimeDependentTransportInfoV1, CudaTimeDependentTransportSessionV1,
    CudaTimeDependentTransportSnapshotV1,
};
#[cfg(feature = "cuda")]
pub use crate::weighted_collective_cuda::run_weighted_point_coulomb_cuda_v1;
/// Run the direct Coulomb v1 CUDA path, or fail loudly when CUDA was not compiled.
#[cfg(not(feature = "cuda"))]
pub fn run_direct_coulomb_cuda_v1(
    particles: ParticleBatch,
    config: DirectCoulombConfigV1,
    precision: DirectCoulombPrecisionV1,
    device_index: usize,
) -> Result<DirectCoulombOutcomeV1, SimulationError> {
    let _ = (particles, config, precision, device_index);
    Err(SimulationError::BackendUnavailable(
        "direct Coulomb CUDA support was not compiled; rebuild with Cargo feature `cuda`"
            .to_owned(),
    ))
}

/// Run the direct Coulomb v2 CUDA path, or fail loudly when CUDA was not compiled.
#[cfg(not(feature = "cuda"))]
pub fn run_direct_coulomb_cuda_v2(
    particles: ParticleBatch,
    config: DirectCoulombConfigV1,
    precision: DirectCoulombPrecisionV1,
    device_index: usize,
) -> Result<DirectCoulombOutcomeV2, SimulationError> {
    let _ = (particles, config, precision, device_index);
    Err(SimulationError::BackendUnavailable(
        "direct Coulomb CUDA support was not compiled; rebuild with Cargo feature `cuda`"
            .to_owned(),
    ))
}

/// Run the coupled FP64 CUDA path, or fail loudly when CUDA was not compiled.
#[cfg(not(feature = "cuda"))]
pub fn run_direct_coulomb_static_program_cuda_v1(
    particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: DirectCoulombStaticProgramConfigV1,
    device_index: usize,
) -> Result<DirectCoulombStaticProgramOutcomeV1, SimulationError> {
    let _ = (particles, program, config, device_index);
    Err(SimulationError::BackendUnavailable(
        "direct Coulomb/static-program CUDA support was not compiled; rebuild with Cargo feature `cuda`"
            .to_owned(),
    ))
}

/// Run weighted-point v1 on CUDA, or fail loudly when CUDA was not compiled.
#[cfg(not(feature = "cuda"))]
pub fn run_weighted_point_coulomb_cuda_v1(
    particles: ParticleBatch,
    weights: Vec<f64>,
    config: WeightedPointCoulombConfigV1,
    precision: WeightedPointCoulombPrecisionV1,
    device_index: usize,
) -> Result<WeightedPointCoulombOutcomeV1, SimulationError> {
    let _ = (particles, weights, config, precision, device_index);
    Err(SimulationError::BackendUnavailable(
        "weighted-point CUDA support was not compiled; rebuild with Cargo feature `cuda`"
            .to_owned(),
    ))
}

#[cfg(feature = "python")]
mod python;
#[cfg(feature = "python")]
mod round_lens_map;
#[cfg(feature = "python")]
mod python_phasor_map;
#[cfg(feature = "python")]
mod python_time_partitions;
#[cfg(all(feature = "python", feature = "cuda"))]
mod python_time_partitions_cuda;
#[cfg(feature = "python")]
mod python_time_transport;

pub use crate::collective::{
    run_direct_coulomb_cpu_v1, run_direct_coulomb_cpu_v2, DirectCoulombConfigV1,
    DirectCoulombDiagnosticsV1, DirectCoulombDiagnosticsV2, DirectCoulombMetadataV1,
    DirectCoulombMetadataV2, DirectCoulombOutcomeV1, DirectCoulombOutcomeV2,
    DirectCoulombPrecisionV1, DirectCoulombSofteningV1, COULOMB_CONSTANT_N_M2_PER_C2,
    DIRECT_COULOMB_MAX_PARTICLES_V1, DIRECT_COULOMB_NBODY_V1, DIRECT_COULOMB_NBODY_V2,
};
pub use crate::collective_guard::{
    run_direct_coulomb_close_approach_guard_cpu_v1, DirectCoulombCloseApproachConfigV1,
    DirectCoulombCloseApproachDiagnosticsV1, DirectCoulombCloseApproachMetadataV1,
    DirectCoulombCloseApproachOutcomeV1, DirectCoulombDriftChordMinimumV1,
    DIRECT_COULOMB_CLOSE_APPROACH_GUARD_V1,
};
pub use crate::collective_static::{
    run_direct_coulomb_static_program_cpu_v1, DirectCoulombStaticProgramConfigV1,
    DirectCoulombStaticProgramDiagnosticsV1, DirectCoulombStaticProgramMetadataV1,
    DirectCoulombStaticProgramOutcomeV1, DIRECT_COULOMB_STATIC_PROGRAM_V1,
};
pub use crate::core::{
    run_glaser_cpu, run_glaser_cpu_with_integrator, run_glaser_cpu_with_precision, run_uniform_cpu,
    run_uniform_cpu_with_integrator, run_uniform_cpu_with_precision, Backend, Diagnostics,
    EnergySummary, GlaserMagneticField, Integrator, ParticleBatch, Precision, RunMetadata,
    SimulationConfig, SimulationError, SimulationOutcome, UniformFields, ELECTRON_CHARGE_C,
    ELECTRON_MASS_KG, SPEED_OF_LIGHT_M_PER_S,
};
pub use crate::map::{
    run_rectilinear_map_cpu_with_precision, MapOutOfBoundsPolicy, RectilinearFieldMap,
};
#[allow(deprecated)]
pub use crate::pic_mesh::{
    apply_electrostatic_pic_negative_laplacian_cpu_v1, compute_electrostatic_pic_field_cpu_v1,
    deposit_electrostatic_pic_cic_cpu_v1, gather_electrostatic_pic_cic_cpu_v1,
    run_electrostatic_pic_mesh_cpu_v1, solve_electrostatic_pic_dirichlet_cpu_v1,
    ElectrostaticPicMeshDiagnosticsV1, ElectrostaticPicMeshMetadataV1,
    ElectrostaticPicMeshOutcomeV1, ElectrostaticPicMeshSpecV1, ElectrostaticPicPoissonConfigV1,
    ElectrostaticPicPoissonDiagnosticsV1, ElectrostaticPicPoissonSolutionV1,
    ELECTROSTATIC_PIC_CIC_DIRICHLET_V1, ELECTROSTATIC_PIC_MAX_FINE_NODES_V1,
    VACUUM_PERMITTIVITY_F_PER_M,
};
pub use crate::pic_runner::{
    run_electrostatic_pic_weighted_kdk_cpu_v1, ElectrostaticPicRunnerConfigV1,
    ElectrostaticPicRunnerDiagnosticsV1, ElectrostaticPicRunnerMetadataV1,
    ElectrostaticPicRunnerOutcomeV1, ELECTROSTATIC_PIC_WEIGHTED_KDK_CPU_V1,
};
pub use crate::program::{
    run_static_field_program_cpu_with_precision, run_static_field_program_cpu_with_remainder,
    StaticFieldProgram, STATIC_FIELD_PROGRAM_ABI_VERSION,
};
pub use crate::program_v2::{
    run_static_field_program_v2_cpu_with_precision, CartesianAxis, MagneticMultipoleField,
    ParallelPlateGapField, StaticFieldProgramV2, StaticFieldTermV2,
    STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
};
pub use crate::program_v3::{
    rectilinear_map_encoded_sha256, rectilinear_map_source_sha256,
    run_static_field_program_v3_cpu_with_precision, StaticFieldProgramV3, StaticFieldTermV3,
    STATIC_FIELD_PROGRAM_V3_ABI_VERSION, STATIC_FIELD_PROGRAM_V3_MAP_DESCRIPTOR_BYTES,
    STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES, STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT,
    STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT,
};
pub use crate::transport_session::{
    NativeTransportAdvance, NativeTransportEvent, NativeTransportEventKind,
    NativeTransportObservationPlane, NativeTransportSession, NativeTransportSessionBackend,
    NativeTransportSessionDescriptor, NativeTransportSessionInfo, NativeTransportSessionState,
    NATIVE_TRANSPORT_SESSION_VERSION,
};
pub use crate::transport_session_v2::{
    NativeTransportAdvanceV2, NativeTransportApertureOutcomeV2, NativeTransportAperturePolicyV2,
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
pub use crate::weighted_collective::{
    run_weighted_point_coulomb_cpu_v1, WeightedPointCoulombConfigV1,
    WeightedPointCoulombDiagnosticsV1, WeightedPointCoulombMetadataV1,
    WeightedPointCoulombOutcomeV1, WeightedPointCoulombPrecisionV1, WeightedPointPairKernelV1,
    WeightedPointWeightSummaryV1, WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2,
    WEIGHTED_POINT_COULOMB_MAX_MARKERS_V1, WEIGHTED_POINT_COULOMB_V1,
};

/// Number of CUDA devices visible to the process.
///
/// A build without the `cuda` feature returns a backend-unavailable error; it
/// does not pretend that the CPU is a GPU backend.
pub fn cuda_device_count() -> Result<usize, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::device_count()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run the spatial Glaser field on CUDA with the backward-compatible Boris default.
pub fn run_glaser_cuda(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    run_glaser_cuda_with_integrator(particles, field, config, Integrator::Boris, device_index)
}

/// Run the spatial Glaser field on the real CUDA `f64` implementation.
pub fn run_glaser_cuda_with_integrator(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_glaser_cuda(particles, field, config, integrator, device_index)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (particles, field, config, integrator, device_index);
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run the spatial Glaser field on CUDA with an explicit precision contract.
pub fn run_glaser_cuda_with_precision(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_glaser_cuda_with_precision(
            particles,
            field,
            config,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            field,
            config,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run the real CUDA `f64` implementation.
pub fn run_uniform_cuda(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    run_uniform_cuda_with_integrator(particles, fields, config, Integrator::Boris, device_index)
}

/// Run the real CUDA `f64` implementation with an explicit integrator.
///
/// [`run_uniform_cuda`] is retained as a source-compatible Boris wrapper.
pub fn run_uniform_cuda_with_integrator(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_uniform_cuda(particles, fields, config, integrator, device_index)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (particles, fields, config, integrator, device_index);
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run the CUDA uniform-field pusher with an explicit precision contract.
pub fn run_uniform_cuda_with_precision(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_uniform_cuda_with_precision(
            particles,
            fields,
            config,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            fields,
            config,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run static-field program ABI v1 on CUDA with an explicit precision contract.
///
/// The program descriptor and particle state are each uploaded once; full
/// steps and the optional remainder step execute while that data remains
/// resident on the selected device.
#[allow(clippy::too_many_arguments)]
pub fn run_static_field_program_cuda_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgram,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_static_field_program_cuda_with_precision(
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run ordered static-field program ABI v2 on CUDA.
///
/// Particle state, the opcode stream, every typed descriptor array, and the
/// per-particle double-precision work diagnostic are uploaded once and remain
/// resident across full-step launch chunks and the optional remainder step.
#[allow(clippy::too_many_arguments)]
pub fn run_static_field_program_v2_cuda_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_static_field_program_v2_cuda_with_precision(
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run additive static-field program ABI v3 on CUDA.
///
/// Analytical descriptors and every rectilinear-map descriptor/axis/field
/// arena are uploaded once for this stateless invocation and remain resident
/// across launch chunks. ABI-v2 symbols and layouts are not reused.
#[allow(clippy::too_many_arguments)]
pub fn run_static_field_program_v3_cuda_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_static_field_program_v3_cuda_with_precision(
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}

/// Run a static rectilinear E/B map on CUDA with an explicit precision contract.
#[allow(clippy::too_many_arguments)]
pub fn run_rectilinear_map_cuda_with_precision(
    particles: ParticleBatch,
    map: RectilinearFieldMap,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    #[cfg(feature = "cuda")]
    {
        cuda::run_rectilinear_map_cuda_with_precision(
            particles,
            map,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            particles,
            map,
            config,
            remainder_dt_s,
            integrator,
            precision,
            device_index,
        );
        Err(SimulationError::BackendUnavailable(
            "CUDA support was not compiled; rebuild with Cargo feature `cuda`".to_owned(),
        ))
    }
}
