//! Additive CPU reference and bounded combined-geometry CUDA implementation of
//! `native_transport_session.v2`.
//!
//! This module extends the fixed-step, resident static-field ABI-v2 session
//! with per-particle lifecycle state, zero-thickness analytical apertures, and
//! closed analytical tracking domains.
//! It intentionally uses the existing validated ABI-v2 CPU pusher as its
//! physical oracle. Active particles are gathered in original-index order for
//! one accepted outer step and scattered back into the same resident slots.
//! Absorbed particles are never compacted out of the public state and remain
//! frozen while later active particles continue.
//!
//! Geometry localization is deliberately bounded: it inspects only the two
//! accepted step endpoints, requires a strict later sign bracket (or exact
//! arrival), and linearly interpolates the accepted endpoint chord. It does
//! not replay a fractional physical step. Consequently, grazing contact and a
//! same-side exit/re-entry can be missed. A step beginning on a plane is
//! suppressed; exact initial ownership is handled once at construction.
//! Tracking domains are the exception to start-on-surface suppression: an
//! accepted chord that starts on a closed domain boundary and immediately
//! leaves it is localized at fraction zero.
//!
//! CUDA v2 owns particle slots, lifecycle masks, passive-plane/aperture/domain
//! localization, and one bounded tagged event queue on one device. CPU and
//! CUDA support the intersection of named closed AABBs and finite axis-aligned
//! cylinders. Finite-thickness apertures, material response, scattering,
//! diffraction, adaptive stepping, and unconditional continuous collision
//! detection remain explicit nonclaims.

use crate::core::{
    kinetic_energies, quantize_vector_to_f32, F32Config, F32ParticleBatch, Integrator,
    ParticleBatch, Precision, SimulationConfig, SimulationError,
};
use crate::program_v2::{PreparedCpuStaticFieldProgramV2, StaticFieldProgramV2};
use crate::program_v3::{
    PreparedCpuStaticFieldProgramV3, StaticFieldProgramV3, StaticFieldTermV3,
    STATIC_FIELD_PROGRAM_V3_MAP_DESCRIPTOR_BYTES,
};
use crate::transport_session::{NativeTransportObservationPlane, NativeTransportSessionBackend};
use std::cmp::Ordering;

#[cfg(feature = "cuda")]
use crate::cuda::{
    PreparedCudaStaticFieldProgramV2, PreparedCudaStaticFieldProgramV3, ResidentCudaApertureV2,
    ResidentCudaGeometryEventV2, ResidentCudaGeometryParticleStatusV2, ResidentCudaGeometryV2Info,
    ResidentCudaPlaneV1, ResidentCudaTrackingDomainV2, RESIDENT_CUDA_APERTURE_ACCEPTED_CHORD_V2,
    RESIDENT_CUDA_APERTURE_BLOCKED_V2, RESIDENT_CUDA_APERTURE_INITIAL_OWNERSHIP_V2,
    RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2, RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2,
    RESIDENT_CUDA_APERTURE_SHAPE_ANNULAR_V2, RESIDENT_CUDA_APERTURE_SHAPE_CIRCULAR_V2,
    RESIDENT_CUDA_APERTURE_SHAPE_RECTANGULAR_V2, RESIDENT_CUDA_APERTURE_TRANSMITTED_V2,
    RESIDENT_CUDA_DOMAIN_AABB_V2, RESIDENT_CUDA_DOMAIN_CYLINDER_V2, RESIDENT_CUDA_DOMAIN_EXITED_V2,
    RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2,
    RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2, RESIDENT_CUDA_GEOMETRY_APERTURE_V2,
    RESIDENT_CUDA_GEOMETRY_DOMAIN_V2, RESIDENT_CUDA_GEOMETRY_PLANE_V2,
    RESIDENT_CUDA_PARTICLE_ACTIVE_V2, RESIDENT_CUDA_PARTICLE_APERTURE_ABSORBED_V2,
    RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2,
};

/// Version marker for the additive per-particle CPU reference contract.
pub const NATIVE_TRANSPORT_SESSION_V2_VERSION: &str = "native_transport_session.v2";

/// Additive map-aware session contract. Geometry and lifecycle records retain
/// their frozen v2 layouts; only the immutable field-program owner is v3.
pub const NATIVE_TRANSPORT_SESSION_V3_VERSION: &str = "native_transport_session.v3";

/// Concise provenance text for the bounded event locator.
pub const NATIVE_TRANSPORT_SESSION_V2_LOCALIZATION_CONTRACT: &str =
    "accepted fixed-step endpoint chord; strict later sign bracket or exact arrival; start-on-plane suppressed; no fractional pusher replay";

/// One zero-thickness aperture opening in its right-handed plane frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NativeTransportApertureShapeV2 {
    Circular {
        radius_m: f64,
    },
    Rectangular {
        half_extent_m: [f64; 2],
    },
    Annular {
        inner_radius_m: f64,
        outer_radius_m: f64,
    },
}

impl NativeTransportApertureShapeV2 {
    fn validate(self, name: &str) -> Result<(), SimulationError> {
        match self {
            Self::Circular { radius_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(SimulationError::InvalidInput(format!(
                        "native transport v2 circular aperture `{name}` radius must be finite and positive"
                    )));
                }
            }
            Self::Rectangular { half_extent_m } => {
                if half_extent_m
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "native transport v2 rectangular aperture `{name}` half extents must be finite and positive"
                    )));
                }
            }
            Self::Annular {
                inner_radius_m,
                outer_radius_m,
            } => {
                if !inner_radius_m.is_finite()
                    || !outer_radius_m.is_finite()
                    || inner_radius_m < 0.0
                    || inner_radius_m >= outer_radius_m
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "native transport v2 annular aperture `{name}` requires finite radii with 0 <= inner < outer"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Closed-opening predicate. Every exact opening edge is transmitted.
    pub fn contains_closed(self, local_u_m: f64, local_v_m: f64) -> bool {
        match self {
            Self::Circular { radius_m } => local_u_m.hypot(local_v_m) <= radius_m,
            Self::Rectangular { half_extent_m } => {
                local_u_m.abs() <= half_extent_m[0] && local_v_m.abs() <= half_extent_m[1]
            }
            Self::Annular {
                inner_radius_m,
                outer_radius_m,
            } => {
                let radius_m = local_u_m.hypot(local_v_m);
                radius_m >= inner_radius_m && radius_m <= outer_radius_m
            }
        }
    }
}

/// Opaque-mask terminal policy. Both policies absorb a blocked particle; the
/// distinction is retained as event provenance for higher-level products.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportAperturePolicyV2 {
    Absorb,
    RecordAndAbsorb,
}

/// Infinite zero-thickness mask on a named plane. The supplied frame is a
/// right-handed orthonormal basis satisfying `u_axis cross v_axis = normal`.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTransportApertureV2 {
    pub name: String,
    pub origin_m: [f64; 3],
    pub normal: [f64; 3],
    pub u_axis: [f64; 3],
    pub v_axis: [f64; 3],
    pub shape: NativeTransportApertureShapeV2,
    pub policy: NativeTransportAperturePolicyV2,
}

impl NativeTransportApertureV2 {
    const FRAME_TOLERANCE: f64 = 1.0e-12;

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.name.trim().is_empty() {
            return Err(SimulationError::InvalidInput(
                "native transport v2 aperture name must be non-empty".to_owned(),
            ));
        }
        validate_plane_frame(
            "aperture",
            &self.name,
            self.origin_m,
            self.normal,
            self.u_axis,
            self.v_axis,
            Self::FRAME_TOLERANCE,
        )?;
        self.shape.validate(&self.name)
    }

    /// Return finite aperture-plane coordinates and the closed opening result.
    pub fn opening_contains(&self, position_m: [f64; 3]) -> Result<bool, SimulationError> {
        let (u_m, v_m) = plane_coordinates(
            "aperture",
            &self.name,
            self.origin_m,
            self.u_axis,
            self.v_axis,
            position_m,
        )?;
        Ok(self.shape.contains_closed(u_m, v_m))
    }
}

/// Global Cartesian axis used by a finite tracking cylinder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportTrackingDomainAxisV2 {
    X,
    Y,
    Z,
}

impl NativeTransportTrackingDomainAxisV2 {
    fn coordinate_index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    fn transverse_indices(self) -> [usize; 2] {
        match self {
            Self::X => [1, 2],
            Self::Y => [0, 2],
            Self::Z => [0, 1],
        }
    }
}

/// Closed analytical shape of one tracking domain. Cylinder transverse-center
/// coordinates follow the ascending global coordinate indices other than the
/// selected axis, matching the public Python `Cylinder` semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NativeTransportTrackingDomainShapeV2 {
    AxisAlignedBox {
        minimum_m: [f64; 3],
        maximum_m: [f64; 3],
    },
    Cylinder {
        axis: NativeTransportTrackingDomainAxisV2,
        axial_min_m: f64,
        axial_max_m: f64,
        radius_m: f64,
        center_transverse_m: [f64; 2],
    },
}

impl NativeTransportTrackingDomainShapeV2 {
    fn validate(self, name: &str) -> Result<(), SimulationError> {
        match self {
            Self::AxisAlignedBox {
                minimum_m,
                maximum_m,
            } => {
                if minimum_m
                    .iter()
                    .chain(maximum_m.iter())
                    .any(|value| !value.is_finite())
                    || (0..3).any(|index| minimum_m[index] >= maximum_m[index])
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "native transport v2 axis-aligned tracking domain `{name}` requires finite bounds with minimum < maximum on every axis"
                    )));
                }
            }
            Self::Cylinder {
                axial_min_m,
                axial_max_m,
                radius_m,
                center_transverse_m,
                ..
            } => {
                if !axial_min_m.is_finite()
                    || !axial_max_m.is_finite()
                    || axial_min_m >= axial_max_m
                    || !radius_m.is_finite()
                    || radius_m <= 0.0
                    || center_transverse_m.iter().any(|value| !value.is_finite())
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "native transport v2 cylindrical tracking domain `{name}` requires finite axial_min < axial_max, a finite positive radius, and a finite transverse center"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Closed membership predicate. Exact faces, caps, and cylindrical sides
    /// belong to the domain.
    pub fn contains_closed(self, position_m: [f64; 3]) -> Result<bool, SimulationError> {
        if position_m.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "native transport v2 tracking-domain membership received a non-finite position"
                    .to_owned(),
            ));
        }
        Ok(match self {
            Self::AxisAlignedBox {
                minimum_m,
                maximum_m,
            } => (0..3).all(|index| {
                position_m[index] >= minimum_m[index] && position_m[index] <= maximum_m[index]
            }),
            Self::Cylinder {
                axis,
                axial_min_m,
                axial_max_m,
                radius_m,
                center_transverse_m,
            } => {
                let axial = position_m[axis.coordinate_index()];
                let transverse = axis.transverse_indices();
                let first = position_m[transverse[0]] - center_transverse_m[0];
                let second = position_m[transverse[1]] - center_transverse_m[1];
                axial >= axial_min_m && axial <= axial_max_m && first.hypot(second) <= radius_m
            }
        })
    }

    /// Locate the first exit of the accepted endpoint chord from this convex
    /// closed shape. The caller must supply an inside start and outside end.
    pub(crate) fn first_exit_fraction(
        self,
        name: &str,
        before_m: [f64; 3],
        after_m: [f64; 3],
    ) -> Result<f64, SimulationError> {
        if !self.contains_closed(before_m)? || self.contains_closed(after_m)? {
            return Err(SimulationError::BackendFailure(format!(
                "native transport v2 tracking domain `{name}` exit locator requires a closed-inside to outside chord"
            )));
        }
        let mut first_exit = 1.0_f64;
        match self {
            Self::AxisAlignedBox {
                minimum_m,
                maximum_m,
            } => {
                for index in 0..3 {
                    let delta = after_m[index] - before_m[index];
                    if !delta.is_finite() {
                        return Err(SimulationError::NumericalFailure(format!(
                            "native transport v2 axis-aligned tracking domain `{name}` chord delta overflowed"
                        )));
                    }
                    let candidate = if after_m[index] < minimum_m[index] {
                        Some((minimum_m[index] - before_m[index]) / delta)
                    } else if after_m[index] > maximum_m[index] {
                        Some((maximum_m[index] - before_m[index]) / delta)
                    } else {
                        None
                    };
                    if let Some(alpha) = candidate {
                        first_exit = first_exit.min(alpha);
                    }
                }
            }
            Self::Cylinder {
                axis,
                axial_min_m,
                axial_max_m,
                radius_m,
                center_transverse_m,
            } => {
                let axial_index = axis.coordinate_index();
                let axial_delta = after_m[axial_index] - before_m[axial_index];
                if !axial_delta.is_finite() {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport v2 cylindrical tracking domain `{name}` axial chord delta overflowed"
                    )));
                }
                if after_m[axial_index] < axial_min_m {
                    first_exit =
                        first_exit.min((axial_min_m - before_m[axial_index]) / axial_delta);
                } else if after_m[axial_index] > axial_max_m {
                    first_exit =
                        first_exit.min((axial_max_m - before_m[axial_index]) / axial_delta);
                }

                let transverse = axis.transverse_indices();
                let before_first = before_m[transverse[0]] - center_transverse_m[0];
                let before_second = before_m[transverse[1]] - center_transverse_m[1];
                let delta_first = after_m[transverse[0]] - before_m[transverse[0]];
                let delta_second = after_m[transverse[1]] - before_m[transverse[1]];
                if !before_first.is_finite()
                    || !before_second.is_finite()
                    || !delta_first.is_finite()
                    || !delta_second.is_finite()
                {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport v2 cylindrical tracking domain `{name}` transverse chord arithmetic overflowed"
                    )));
                }
                let after_first = after_m[transverse[0]] - center_transverse_m[0];
                let after_second = after_m[transverse[1]] - center_transverse_m[1];
                if !after_first.is_finite() || !after_second.is_finite() {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport v2 cylindrical tracking domain `{name}` transverse chord endpoint overflowed"
                    )));
                }
                if after_first.hypot(after_second) > radius_m {
                    // Normalize the quadratic before forming squares and the
                    // discriminant. All normalized magnitudes are <= 1, so
                    // finite descriptors/endpoints cannot silently turn the
                    // closed-cylinder comparison into `inf <= inf`.
                    let scale = before_first
                        .abs()
                        .max(before_second.abs())
                        .max(delta_first.abs())
                        .max(delta_second.abs())
                        .max(radius_m);
                    let normalized_before_first = before_first / scale;
                    let normalized_before_second = before_second / scale;
                    let normalized_delta_first = delta_first / scale;
                    let normalized_delta_second = delta_second / scale;
                    let normalized_radius = radius_m / scale;
                    let normalized_radius_squared = normalized_radius * normalized_radius;
                    if normalized_radius_squared == 0.0 {
                        return Err(SimulationError::NumericalFailure(format!(
                            "native transport v2 cylindrical tracking domain `{name}` radial exit scale erased the finite radius"
                        )));
                    }
                    let quadratic = normalized_delta_first.mul_add(
                        normalized_delta_first,
                        normalized_delta_second * normalized_delta_second,
                    );
                    let linear = 2.0
                        * normalized_before_first.mul_add(
                            normalized_delta_first,
                            normalized_before_second * normalized_delta_second,
                        );
                    let constant = normalized_before_first.mul_add(
                        normalized_before_first,
                        normalized_before_second * normalized_before_second,
                    ) - normalized_radius_squared;
                    let discriminant = linear.mul_add(linear, -4.0 * quadratic * constant);
                    if !quadratic.is_finite()
                        || quadratic <= 0.0
                        || !discriminant.is_finite()
                        || discriminant < 0.0
                    {
                        return Err(SimulationError::NumericalFailure(format!(
                            "native transport v2 cylindrical tracking domain `{name}` produced an invalid radial exit quadratic"
                        )));
                    }
                    let root = discriminant.sqrt();
                    let radial_exit = if linear >= 0.0 {
                        let denominator = linear + root;
                        if denominator == 0.0 {
                            0.0
                        } else {
                            (-2.0 * constant) / denominator
                        }
                    } else {
                        (-linear + root) / (2.0 * quadratic)
                    };
                    if !radial_exit.is_finite()
                        || !(0.0..=1.0).contains(&radial_exit)
                        || (radial_exit == 0.0 && linear < 0.0)
                    {
                        return Err(SimulationError::NumericalFailure(format!(
                            "native transport v2 cylindrical tracking domain `{name}` produced invalid radial chord-exit fraction {radial_exit:.17e}"
                        )));
                    }
                    let localized_first = radial_exit.mul_add(delta_first, before_first);
                    let localized_second = radial_exit.mul_add(delta_second, before_second);
                    let localized_radius = localized_first.hypot(localized_second);
                    let residual_tolerance =
                        64.0 * f64::EPSILON * localized_radius.abs().max(radius_m);
                    if !localized_radius.is_finite()
                        || (localized_radius - radius_m).abs() > residual_tolerance
                    {
                        return Err(SimulationError::NumericalFailure(format!(
                            "native transport v2 cylindrical tracking domain `{name}` radial exit failed its boundary residual check"
                        )));
                    }
                    first_exit = first_exit.min(radial_exit);
                }
            }
        }
        if first_exit == 0.0 {
            // Canonicalize a possible `-0.0` from outward lower-face/cap
            // division so event clocks and total ordering use positive zero.
            first_exit = 0.0;
        }
        if !first_exit.is_finite() || !(0.0..=1.0).contains(&first_exit) {
            return Err(SimulationError::NumericalFailure(format!(
                "native transport v2 tracking domain `{name}` produced invalid chord-exit fraction {first_exit:.17e}"
            )));
        }
        Ok(first_exit)
    }
}

/// Terminal provenance attached to a tracking-domain exit. Both variants
/// remove and freeze the particle in this resident-session contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportTrackingDomainPolicyV2 {
    Terminate,
    RecordExitAndRemove,
}

/// One named closed tracking volume in global Cartesian coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTransportTrackingDomainV2 {
    pub name: String,
    pub shape: NativeTransportTrackingDomainShapeV2,
    pub policy: NativeTransportTrackingDomainPolicyV2,
}

impl NativeTransportTrackingDomainV2 {
    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.name.trim().is_empty() {
            return Err(SimulationError::InvalidInput(
                "native transport v2 tracking domain name must be non-empty".to_owned(),
            ));
        }
        self.shape.validate(&self.name)
    }

    pub fn contains_closed(&self, position_m: [f64; 3]) -> Result<bool, SimulationError> {
        self.shape.contains_closed(position_m)
    }
}

/// Immutable construction input. `event_capacity` is one total bound shared
/// by initial ownership, passive crossings, aperture crossings, domain exits,
/// and terminal time-limit records over the entire session lifetime.
#[derive(Debug, Clone)]
pub struct NativeTransportSessionV2Descriptor {
    pub program: StaticFieldProgramV2,
    pub backend: NativeTransportSessionBackend,
    pub precision: Precision,
    pub integrator: Integrator,
    pub particles: ParticleBatch,
    pub config: SimulationConfig,
    pub observation_planes: Vec<NativeTransportObservationPlane>,
    pub apertures: Vec<NativeTransportApertureV2>,
    /// Named closed domains composed by intersection: a particle is active
    /// only while it belongs to every supplied domain.
    pub tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    pub event_capacity: usize,
}

/// Map-aware construction input. Geometry, lifecycle, and bounded event
/// semantics are intentionally identical to [`NativeTransportSessionV2Descriptor`].
#[derive(Debug, Clone)]
pub struct NativeTransportSessionV3Descriptor {
    pub program: StaticFieldProgramV3,
    pub backend: NativeTransportSessionBackend,
    pub precision: Precision,
    pub integrator: Integrator,
    pub particles: ParticleBatch,
    pub config: SimulationConfig,
    pub observation_planes: Vec<NativeTransportObservationPlane>,
    pub apertures: Vec<NativeTransportApertureV2>,
    pub tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    pub event_capacity: usize,
}

/// Session ownership state, separate from each particle's terminal status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportSessionV2State {
    Ready,
    Active,
    Completed,
    Failed,
    Closed,
}

/// Per-particle lifecycle. Particle slots and indices never change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportParticleStatusV2 {
    Active,
    ApertureAbsorbed,
    DomainExited,
    TimeLimit,
}

/// Typed terminal failure retained after a failed advance transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportSessionV2FailureKind {
    Capacity,
    Numerical,
    Backend,
}

/// Direction of kinetic momentum through an owned/crossed plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportCrossingDirectionV2 {
    PositiveNormal,
    NegativeNormal,
    Tangential,
}

/// Aperture opening decision. Transmitted contacts are passive; blocked
/// contacts terminally freeze the particle at the chord-localized state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportApertureOutcomeV2 {
    Transmitted,
    Blocked,
}

/// Structured event kind. Indices address the canonical descriptor slices
/// exposed by [`NativeTransportSessionV2::observation_planes`] and
/// [`NativeTransportSessionV2::apertures`]. Apertures are canonicalized by
/// name at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportEventKindV2 {
    ObservationPlane {
        plane_index: usize,
        direction: NativeTransportCrossingDirectionV2,
    },
    Aperture {
        aperture_index: usize,
        direction: NativeTransportCrossingDirectionV2,
        outcome: NativeTransportApertureOutcomeV2,
        policy: NativeTransportAperturePolicyV2,
    },
    DomainExit {
        domain_index: usize,
        policy: NativeTransportTrackingDomainPolicyV2,
    },
    TimeLimit,
}

/// Provenance for the location stored in an event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NativeTransportEventLocalizationV2 {
    InitialStateOwnership,
    AcceptedStepChord {
        /// Zero-based global accepted outer-step index.
        step_index: u64,
        /// Closed chord fraction. Plane crossings produce `0 < f <= 1`;
        /// tracking-domain boundary departure can produce `f = 0`.
        fraction: f64,
    },
    FixedTimeLimit {
        completed_steps: u64,
    },
}

/// Deterministically ordered SI event record.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTransportEventV2 {
    pub sequence: u64,
    pub particle_index: usize,
    pub kind: NativeTransportEventKindV2,
    pub localization: NativeTransportEventLocalizationV2,
    pub time_s: f64,
    pub position_m: [f64; 3],
    pub momentum_kg_m_s: [f64; 3],
}

/// Result of one committed advance call. Early terminal geometry may make
/// `advanced_steps` smaller than `requested_steps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeTransportAdvanceV2 {
    pub requested_steps: u64,
    pub advanced_steps: u64,
    pub events_added: usize,
    pub active_particle_count: usize,
    pub completed: bool,
}

/// CPU ownership and lifecycle telemetry. Counts describe committed state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeTransportSessionV2Info {
    pub backend: NativeTransportSessionBackend,
    pub precision: Precision,
    pub integrator: Integrator,
    pub particle_count: usize,
    pub active_particle_count: usize,
    pub aperture_absorbed_particle_count: usize,
    pub domain_exit_particle_count: usize,
    pub time_limit_particle_count: usize,
    pub resident_state_bytes: usize,
    pub event_capacity: usize,
    pub event_count: usize,
    pub advance_call_count: u64,
    pub advanced_steps: u64,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    /// Total resident bytes owned by the tagged plane/aperture/domain queue.
    pub resident_geometry_bytes: usize,
    /// Compatibility alias for `resident_geometry_bytes`.
    pub resident_aperture_bytes: usize,
    pub descriptor_upload_count: u64,
    /// Number of device-to-host geometry event transfer calls.
    pub event_download_count: u64,
    /// Total geometry records transferred from the append-only device queue.
    pub event_record_download_count: u64,
    /// Total payload bytes transferred for geometry event records.
    pub event_download_bytes: u64,
    /// Exact full lifecycle snapshots downloaded from CUDA. Active sessions
    /// use event-derived deltas; CUDA is therefore at most one at completion.
    pub status_download_count: u64,
    /// Total lifecycle records transferred in exact terminal snapshots.
    pub status_record_download_count: u64,
    /// Total lifecycle snapshot payload bytes transferred.
    pub status_download_bytes: u64,
    /// Bytes reserved for initial kinetic energies and per-particle maxima.
    /// Zero when the compiled program contains a nonzero electric field.
    pub resident_conservation_bytes: usize,
    /// Terminal diagnostic downloads. CPU remains zero; CUDA is at most one.
    pub conservation_download_count: u64,
    pub conservation_applicable: bool,
    /// True only after the complete per-particle vector is available.
    pub conservation_available: bool,
    pub failure_kind: Option<NativeTransportSessionV2FailureKind>,
    /// CPU transactions fail at the first capacity breach, so this is 0 or 1.
    pub event_overflow_count: u64,
}

/// Additive map-residency telemetry for a native transport v3 owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeTransportSessionV3Info {
    pub base: NativeTransportSessionV2Info,
    pub map_count: usize,
    pub resident_map_descriptor_bytes: usize,
    pub resident_map_axis_bytes: usize,
    pub resident_map_field_bytes: usize,
    pub resident_map_bytes: usize,
    /// One immutable upload for CUDA and zero device uploads for CPU.
    pub map_upload_count: u64,
}

#[derive(Debug, Clone, Copy)]
struct NativeTransportMapLayoutV3 {
    map_count: usize,
    descriptor_bytes: usize,
    axis_bytes: usize,
    field_bytes: usize,
    total_bytes: usize,
}

#[derive(Debug)]
enum NativeTransportProgram {
    V2(StaticFieldProgramV2),
    V3(StaticFieldProgramV3),
}

impl NativeTransportProgram {
    fn electric_is_zero(&self) -> bool {
        match self {
            Self::V2(program) => program.electric_is_zero(),
            Self::V3(program) => program.electric_is_zero(),
        }
    }
}

#[derive(Debug)]
struct NativeTransportSessionDescriptor {
    program: NativeTransportProgram,
    backend: NativeTransportSessionBackend,
    precision: Precision,
    integrator: Integrator,
    particles: ParticleBatch,
    config: SimulationConfig,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    event_capacity: usize,
}

#[derive(Debug)]
enum PreparedCpuStaticFieldProgram {
    V2(PreparedCpuStaticFieldProgramV2),
    V3(PreparedCpuStaticFieldProgramV3),
}

impl PreparedCpuStaticFieldProgram {
    fn run(
        &self,
        particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<crate::core::SimulationOutcome, SimulationError> {
        match self {
            Self::V2(program) => program.run(particles, config, remainder_dt_s),
            Self::V3(program) => program.run(particles, config, remainder_dt_s),
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Debug)]
enum PreparedCudaStaticFieldProgram {
    V2(PreparedCudaStaticFieldProgramV2),
    V3(PreparedCudaStaticFieldProgramV3),
}

#[cfg(feature = "cuda")]
impl PreparedCudaStaticFieldProgram {
    fn resident_info(
        &self,
    ) -> Result<crate::cuda::ResidentCudaStaticProgramV2Info, SimulationError> {
        match self {
            Self::V2(program) => program.resident_info(),
            Self::V3(program) => {
                let info = program.resident_info()?;
                Ok(crate::cuda::ResidentCudaStaticProgramV2Info {
                    contract_version: info.contract_version,
                    state_precision: info.state_precision,
                    device_index: info.device_index,
                    state_loaded: info.state_loaded,
                    particle_count: info.particle_count,
                    workspace_capacity: info.workspace_capacity,
                    resident_state_bytes: info.resident_state_bytes,
                    state_upload_count: info.state_upload_count,
                    state_download_count: info.state_download_count,
                    advance_call_count: info.advance_call_count,
                    completed_steps: info.completed_steps,
                })
            }
        }
    }

    fn resident_geometry_info_v2(&self) -> Result<ResidentCudaGeometryV2Info, SimulationError> {
        match self {
            Self::V2(program) => program.resident_geometry_info_v2(),
            Self::V3(program) => program.resident_geometry_info_v2(),
        }
    }

    fn configure_resident_geometry_v2(
        &mut self,
        planes: &[ResidentCudaPlaneV1],
        apertures: &[ResidentCudaApertureV2],
        domains: &[ResidentCudaTrackingDomainV2],
        event_capacity: usize,
        track_energy_drift: bool,
        diagnostic_mass_kg: f64,
    ) -> Result<(), SimulationError> {
        match self {
            Self::V2(program) => program.configure_resident_geometry_v2(
                planes,
                apertures,
                domains,
                event_capacity,
                track_energy_drift,
                diagnostic_mass_kg,
            ),
            Self::V3(program) => program.configure_resident_geometry_v2(
                planes,
                apertures,
                domains,
                event_capacity,
                track_energy_drift,
                diagnostic_mass_kg,
            ),
        }
    }

    fn advance_resident_geometry_v2(
        &mut self,
        config: SimulationConfig,
        steps: u64,
    ) -> Result<u64, SimulationError> {
        match self {
            Self::V2(program) => program.advance_resident_geometry_v2(config, steps),
            Self::V3(program) => program.advance_resident_geometry_v2(config, steps),
        }
    }

    fn download_resident_geometry_events_v2_from(
        &mut self,
        event_offset: usize,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        match self {
            Self::V2(program) => program.download_resident_geometry_events_v2_from(event_offset),
            Self::V3(program) => program.download_resident_geometry_events_v2_from(event_offset),
        }
    }

    fn download_resident_geometry_events_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        match self {
            Self::V2(program) => program.download_resident_geometry_events_v2(),
            Self::V3(program) => program.download_resident_geometry_events_v2(),
        }
    }

    fn download_resident_geometry_statuses_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryParticleStatusV2>, SimulationError> {
        match self {
            Self::V2(program) => program.download_resident_geometry_statuses_v2(),
            Self::V3(program) => program.download_resident_geometry_statuses_v2(),
        }
    }

    fn download_resident_geometry_energy_drift_v2(&mut self) -> Result<Vec<f64>, SimulationError> {
        match self {
            Self::V2(program) => program.download_resident_geometry_energy_drift_v2(),
            Self::V3(program) => program.download_resident_geometry_energy_drift_v2(),
        }
    }

    fn download_resident_state(&mut self) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
        match self {
            Self::V2(program) => program.download_resident_state(),
            Self::V3(program) => program.download_resident_state(),
        }
    }

    fn close(&mut self) -> Result<(), SimulationError> {
        match self {
            Self::V2(program) => program.close(),
            Self::V3(program) => program.close(),
        }
    }
}

#[derive(Debug)]
enum NativeTransportRuntimeV2 {
    Cpu(PreparedCpuStaticFieldProgram),
    #[cfg(feature = "cuda")]
    Cuda(PreparedCudaStaticFieldProgram),
}

#[derive(Debug)]
pub struct NativeTransportSessionV2 {
    runtime: NativeTransportRuntimeV2,
    backend: NativeTransportSessionBackend,
    precision: Precision,
    integrator: Integrator,
    terminal_config: SimulationConfig,
    particles: ParticleBatch,
    particle_statuses: Vec<NativeTransportParticleStatusV2>,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    event_capacity: usize,
    events: Vec<NativeTransportEventV2>,
    advanced_steps: u64,
    advance_call_count: u64,
    state: NativeTransportSessionV2State,
    failure_kind: Option<NativeTransportSessionV2FailureKind>,
    particles_available: bool,
    conservation_applicable: bool,
    initial_kinetic_energies_j: Option<Vec<f64>>,
    maximum_relative_kinetic_energy_drift_by_particle: Option<Vec<f64>>,
}

#[derive(Debug)]
struct GeometryCandidateV2 {
    alpha: f64,
    component_name: String,
    event: NativeTransportEventV2,
    blocks: bool,
}

#[derive(Debug)]
struct AdvanceFailureV2 {
    kind: NativeTransportSessionV2FailureKind,
    error: SimulationError,
}

impl AdvanceFailureV2 {
    fn capacity(error: SimulationError) -> Self {
        Self {
            kind: NativeTransportSessionV2FailureKind::Capacity,
            error,
        }
    }
}

impl From<SimulationError> for AdvanceFailureV2 {
    fn from(error: SimulationError) -> Self {
        let kind = match &error {
            SimulationError::NumericalFailure(_) => NativeTransportSessionV2FailureKind::Numerical,
            SimulationError::BackendFailure(message) if message.contains("capacity") => {
                NativeTransportSessionV2FailureKind::Capacity
            }
            SimulationError::InvalidInput(_)
            | SimulationError::BackendUnavailable(_)
            | SimulationError::BackendFailure(_) => NativeTransportSessionV2FailureKind::Backend,
        };
        Self { kind, error }
    }
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn interpolate(before: [f64; 3], after: [f64; 3], alpha: f64) -> [f64; 3] {
    [
        before[0] + alpha * (after[0] - before[0]),
        before[1] + alpha * (after[1] - before[1]),
        before[2] + alpha * (after[2] - before[2]),
    ]
}

fn fixed_step_boundary_time(dt_s: f64, completed_steps: u64) -> Result<f64, SimulationError> {
    let time_s = dt_s * completed_steps as f64;
    if !time_s.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "native transport v2 event time became non-finite".to_owned(),
        ));
    }
    Ok(time_s)
}

fn fixed_step_chord_time(dt_s: f64, step_index: u64, alpha: f64) -> Result<f64, SimulationError> {
    if alpha == 1.0 {
        let completed_steps = step_index.checked_add(1).ok_or_else(|| {
            SimulationError::BackendFailure(
                "native transport v2 event-step accounting overflowed".to_owned(),
            )
        })?;
        return fixed_step_boundary_time(dt_s, completed_steps);
    }
    let time_s = dt_s * step_index as f64 + alpha * dt_s;
    if !time_s.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "native transport v2 geometry-event time became non-finite".to_owned(),
        ));
    }
    Ok(time_s)
}

fn validate_plane_frame(
    geometry_kind: &str,
    name: &str,
    origin_m: [f64; 3],
    normal: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    tolerance: f64,
) -> Result<(), SimulationError> {
    for (label, vector) in [
        ("origin_m", origin_m),
        ("normal", normal),
        ("u_axis", u_axis),
        ("v_axis", v_axis),
    ] {
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::InvalidInput(format!(
                "native transport v2 {geometry_kind} `{name}` {label} must be finite"
            )));
        }
    }
    for (label, axis) in [("normal", normal), ("u_axis", u_axis), ("v_axis", v_axis)] {
        let norm = dot(axis, axis).sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > tolerance {
            return Err(SimulationError::InvalidInput(format!(
                "native transport v2 {geometry_kind} `{name}` {label} must have unit norm within {tolerance:.1e}"
            )));
        }
    }
    for (left_name, left, right_name, right) in [
        ("normal", normal, "u_axis", u_axis),
        ("normal", normal, "v_axis", v_axis),
        ("u_axis", u_axis, "v_axis", v_axis),
    ] {
        if dot(left, right).abs() > tolerance {
            return Err(SimulationError::InvalidInput(format!(
                "native transport v2 {geometry_kind} `{name}` {left_name} and {right_name} must be orthogonal within {tolerance:.1e}"
            )));
        }
    }
    let handedness = dot(cross(u_axis, v_axis), normal);
    if !handedness.is_finite() || (handedness - 1.0).abs() > tolerance {
        return Err(SimulationError::InvalidInput(format!(
            "native transport v2 {geometry_kind} `{name}` frame must be right-handed with u_axis cross v_axis equal to normal"
        )));
    }
    Ok(())
}

fn plane_coordinates(
    geometry_kind: &str,
    name: &str,
    origin_m: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    position_m: [f64; 3],
) -> Result<(f64, f64), SimulationError> {
    let offset = subtract(position_m, origin_m);
    let u_m = dot(offset, u_axis);
    let v_m = dot(offset, v_axis);
    if !u_m.is_finite() || !v_m.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "native transport v2 {geometry_kind} `{name}` produced non-finite plane coordinates"
        )));
    }
    Ok((u_m, v_m))
}

pub(crate) fn signed_distance(
    geometry_kind: &str,
    name: &str,
    origin_m: [f64; 3],
    normal: [f64; 3],
    position_m: [f64; 3],
) -> Result<f64, SimulationError> {
    let distance = dot(subtract(position_m, origin_m), normal);
    if !distance.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "native transport v2 {geometry_kind} `{name}` produced a non-finite signed distance"
        )));
    }
    Ok(distance)
}

pub(crate) fn observation_contains(
    plane: &NativeTransportObservationPlane,
    position_m: [f64; 3],
) -> Result<bool, SimulationError> {
    let (u_m, v_m) = plane_coordinates(
        "observation plane",
        &plane.name,
        plane.origin_m,
        plane.u_axis,
        plane.v_axis,
        position_m,
    )?;
    Ok(u_m.abs() <= plane.half_extent_m[0] && v_m.abs() <= plane.half_extent_m[1])
}

pub(crate) fn strict_later_bracket(before_distance: f64, after_distance: f64) -> bool {
    before_distance != 0.0
        && (after_distance == 0.0
            || (before_distance < 0.0 && after_distance > 0.0)
            || (before_distance > 0.0 && after_distance < 0.0))
}

pub(crate) fn chord_fraction(
    before_distance: f64,
    after_distance: f64,
) -> Result<f64, SimulationError> {
    let alpha = before_distance / (before_distance - after_distance);
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) || alpha == 0.0 {
        return Err(SimulationError::NumericalFailure(format!(
            "native transport v2 produced invalid strict-chord fraction {alpha:.17e}"
        )));
    }
    Ok(alpha)
}

fn particle_position(particles: &ParticleBatch, index: usize) -> [f64; 3] {
    [particles.x[index], particles.y[index], particles.z[index]]
}

fn particle_momentum(particles: &ParticleBatch, index: usize) -> [f64; 3] {
    [
        particles.px[index],
        particles.py[index],
        particles.pz[index],
    ]
}

fn set_particle(
    particles: &mut ParticleBatch,
    index: usize,
    position_m: [f64; 3],
    momentum_kg_m_s: [f64; 3],
) {
    particles.x[index] = position_m[0];
    particles.y[index] = position_m[1];
    particles.z[index] = position_m[2];
    particles.px[index] = momentum_kg_m_s[0];
    particles.py[index] = momentum_kg_m_s[1];
    particles.pz[index] = momentum_kg_m_s[2];
}

pub(crate) fn direction(
    momentum_kg_m_s: [f64; 3],
    normal: [f64; 3],
) -> Result<NativeTransportCrossingDirectionV2, SimulationError> {
    let normal_momentum = dot(momentum_kg_m_s, normal);
    if !normal_momentum.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "native transport v2 plane-normal momentum became non-finite".to_owned(),
        ));
    }
    Ok(if normal_momentum > 0.0 {
        NativeTransportCrossingDirectionV2::PositiveNormal
    } else if normal_momentum < 0.0 {
        NativeTransportCrossingDirectionV2::NegativeNormal
    } else {
        NativeTransportCrossingDirectionV2::Tangential
    })
}

fn executed_precision_particles(
    particles: &ParticleBatch,
    precision: Precision,
) -> Result<ParticleBatch, SimulationError> {
    if precision == Precision::Float32 {
        Ok(F32ParticleBatch::from_f64(particles)?.into_f64())
    } else {
        Ok(particles.clone())
    }
}

fn gather_particles(
    particles: &ParticleBatch,
    indices: &[usize],
) -> Result<ParticleBatch, SimulationError> {
    let positions = indices
        .iter()
        .map(|index| particle_position(particles, *index))
        .collect::<Vec<_>>();
    let momenta = indices
        .iter()
        .map(|index| particle_momentum(particles, *index))
        .collect::<Vec<_>>();
    ParticleBatch::from_aos(&positions, &momenta)
}

fn event_kind_priority(kind: NativeTransportEventKindV2) -> u8 {
    match kind {
        NativeTransportEventKindV2::ObservationPlane { .. } => 0,
        NativeTransportEventKindV2::Aperture {
            outcome: NativeTransportApertureOutcomeV2::Transmitted,
            ..
        } => 1,
        NativeTransportEventKindV2::Aperture {
            outcome: NativeTransportApertureOutcomeV2::Blocked,
            ..
        } => 2,
        NativeTransportEventKindV2::DomainExit { .. } => 3,
        NativeTransportEventKindV2::TimeLimit => 4,
    }
}

fn event_component_name<'a>(
    event: &NativeTransportEventV2,
    observation_planes: &'a [NativeTransportObservationPlane],
    apertures: &'a [NativeTransportApertureV2],
    tracking_domains: &'a [NativeTransportTrackingDomainV2],
) -> &'a str {
    match event.kind {
        NativeTransportEventKindV2::ObservationPlane { plane_index, .. } => {
            &observation_planes[plane_index].name
        }
        NativeTransportEventKindV2::Aperture { aperture_index, .. } => {
            &apertures[aperture_index].name
        }
        NativeTransportEventKindV2::DomainExit { domain_index, .. } => {
            &tracking_domains[domain_index].name
        }
        NativeTransportEventKindV2::TimeLimit => "",
    }
}

fn event_causal_epoch(event: &NativeTransportEventV2) -> u64 {
    match event.localization {
        NativeTransportEventLocalizationV2::InitialStateOwnership => 0,
        NativeTransportEventLocalizationV2::AcceptedStepChord { step_index, .. } => {
            // A valid accepted step cannot have u64::MAX as its zero-based
            // index, but saturation keeps ordering total for defensive use.
            step_index.saturating_add(1)
        }
        NativeTransportEventLocalizationV2::FixedTimeLimit { completed_steps } => completed_steps,
    }
}

pub(crate) fn event_order(
    left: &NativeTransportEventV2,
    right: &NativeTransportEventV2,
    observation_planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    tracking_domains: &[NativeTransportTrackingDomainV2],
) -> Ordering {
    left.time_s
        .total_cmp(&right.time_s)
        .then_with(|| event_causal_epoch(left).cmp(&event_causal_epoch(right)))
        .then_with(|| event_kind_priority(left.kind).cmp(&event_kind_priority(right.kind)))
        .then_with(|| left.particle_index.cmp(&right.particle_index))
        .then_with(|| {
            event_component_name(left, observation_planes, apertures, tracking_domains).cmp(
                event_component_name(right, observation_planes, apertures, tracking_domains),
            )
        })
}

fn push_staged_event(
    staged: &mut Vec<NativeTransportEventV2>,
    committed_count: usize,
    event_capacity: usize,
    event: NativeTransportEventV2,
) -> Result<(), AdvanceFailureV2> {
    let prospective = committed_count
        .checked_add(staged.len())
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| {
            AdvanceFailureV2::capacity(SimulationError::BackendFailure(
                "native transport v2 event accounting overflowed".to_owned(),
            ))
        })?;
    if prospective > event_capacity {
        return Err(AdvanceFailureV2::capacity(SimulationError::BackendFailure(
            format!("native transport v2 total event capacity {event_capacity} was exceeded"),
        )));
    }
    staged.try_reserve(1).map_err(|error| {
        AdvanceFailureV2::from(SimulationError::BackendFailure(format!(
            "native transport v2 event allocation failed: {error}"
        )))
    })?;
    staged.push(event);
    Ok(())
}

fn sort_and_sequence(
    events: &mut [NativeTransportEventV2],
    sequence_base: usize,
    observation_planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    tracking_domains: &[NativeTransportTrackingDomainV2],
) -> Result<(), SimulationError> {
    events.sort_by(|left, right| {
        event_order(left, right, observation_planes, apertures, tracking_domains)
    });
    for (offset, event) in events.iter_mut().enumerate() {
        let sequence = sequence_base.checked_add(offset).ok_or_else(|| {
            SimulationError::BackendFailure(
                "native transport v2 event sequence accounting overflowed".to_owned(),
            )
        })?;
        event.sequence = u64::try_from(sequence).map_err(|_| {
            SimulationError::BackendFailure(
                "native transport v2 event sequence exceeded the u64 range".to_owned(),
            )
        })?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn encode_cuda_aperture_v2(aperture: &NativeTransportApertureV2) -> ResidentCudaApertureV2 {
    let (shape, opening_m) = match aperture.shape {
        NativeTransportApertureShapeV2::Circular { radius_m } => {
            (RESIDENT_CUDA_APERTURE_SHAPE_CIRCULAR_V2, [radius_m, 0.0])
        }
        NativeTransportApertureShapeV2::Rectangular { half_extent_m } => {
            (RESIDENT_CUDA_APERTURE_SHAPE_RECTANGULAR_V2, half_extent_m)
        }
        NativeTransportApertureShapeV2::Annular {
            inner_radius_m,
            outer_radius_m,
        } => (
            RESIDENT_CUDA_APERTURE_SHAPE_ANNULAR_V2,
            [inner_radius_m, outer_radius_m],
        ),
    };
    ResidentCudaApertureV2 {
        origin_m: aperture.origin_m,
        tangent_u: aperture.u_axis,
        tangent_v: aperture.v_axis,
        normal: aperture.normal,
        shape,
        policy: match aperture.policy {
            NativeTransportAperturePolicyV2::Absorb => RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2,
            NativeTransportAperturePolicyV2::RecordAndAbsorb => {
                RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2
            }
        },
        opening_m,
    }
}

#[cfg(feature = "cuda")]
fn encode_cuda_plane_v2(plane: &NativeTransportObservationPlane) -> ResidentCudaPlaneV1 {
    ResidentCudaPlaneV1 {
        origin_m: plane.origin_m,
        tangent_u: plane.u_axis,
        tangent_v: plane.v_axis,
        normal: plane.normal,
        half_extent_m: plane.half_extent_m,
    }
}

#[cfg(feature = "cuda")]
fn encode_cuda_domain_policy_v2(policy: NativeTransportTrackingDomainPolicyV2) -> u32 {
    match policy {
        NativeTransportTrackingDomainPolicyV2::Terminate => {
            RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2
        }
        NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove => {
            RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2
        }
    }
}

#[cfg(feature = "cuda")]
fn encode_cuda_tracking_domain_v2(
    domain: &NativeTransportTrackingDomainV2,
) -> ResidentCudaTrackingDomainV2 {
    let policy = encode_cuda_domain_policy_v2(domain.policy);
    match domain.shape {
        NativeTransportTrackingDomainShapeV2::AxisAlignedBox {
            minimum_m,
            maximum_m,
        } => ResidentCudaTrackingDomainV2 {
            minimum_m,
            maximum_m,
            center_transverse_m: [0.0; 2],
            axial_min_m: 0.0,
            axial_max_m: 0.0,
            radius_m: 0.0,
            kind: RESIDENT_CUDA_DOMAIN_AABB_V2,
            axis: 0,
            policy,
            reserved: 0,
        },
        NativeTransportTrackingDomainShapeV2::Cylinder {
            axis,
            axial_min_m,
            axial_max_m,
            radius_m,
            center_transverse_m,
        } => ResidentCudaTrackingDomainV2 {
            minimum_m: [0.0; 3],
            maximum_m: [0.0; 3],
            center_transverse_m,
            axial_min_m,
            axial_max_m,
            radius_m,
            kind: RESIDENT_CUDA_DOMAIN_CYLINDER_V2,
            axis: axis.coordinate_index() as u32,
            policy,
            reserved: 0,
        },
    }
}

#[cfg(feature = "cuda")]
fn decode_cuda_direction_v2(
    code: i32,
) -> Result<NativeTransportCrossingDirectionV2, SimulationError> {
    match code {
        1 => Ok(NativeTransportCrossingDirectionV2::PositiveNormal),
        -1 => Ok(NativeTransportCrossingDirectionV2::NegativeNormal),
        0 => Ok(NativeTransportCrossingDirectionV2::Tangential),
        _ => Err(SimulationError::BackendFailure(format!(
            "resident CUDA aperture-v2 returned unknown direction code {code}"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn decode_cuda_domain_policy_v2(
    code: u32,
) -> Result<NativeTransportTrackingDomainPolicyV2, SimulationError> {
    match code {
        RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2 => {
            Ok(NativeTransportTrackingDomainPolicyV2::Terminate)
        }
        RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2 => {
            Ok(NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove)
        }
        _ => Err(SimulationError::BackendFailure(format!(
            "resident CUDA geometry-v2 returned unknown tracking-domain policy code {code}"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn decode_cuda_geometry_event_v2(
    event: ResidentCudaGeometryEventV2,
    observation_planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    tracking_domains: &[NativeTransportTrackingDomainV2],
    dt_s: f64,
) -> Result<NativeTransportEventV2, SimulationError> {
    let particle_index = usize::try_from(event.particle_index).map_err(|_| {
        SimulationError::BackendFailure(
            "resident CUDA geometry-v2 particle index exceeds usize".to_owned(),
        )
    })?;
    let descriptor_index = usize::try_from(event.descriptor_index).map_err(|_| {
        SimulationError::BackendFailure(
            "resident CUDA geometry-v2 descriptor index exceeds usize".to_owned(),
        )
    })?;
    let (localization, time_s) = match event.localization {
        RESIDENT_CUDA_APERTURE_INITIAL_OWNERSHIP_V2 => (
            NativeTransportEventLocalizationV2::InitialStateOwnership,
            0.0,
        ),
        RESIDENT_CUDA_APERTURE_ACCEPTED_CHORD_V2 => (
            NativeTransportEventLocalizationV2::AcceptedStepChord {
                step_index: event.step_index,
                fraction: event.fraction,
            },
            fixed_step_chord_time(dt_s, event.step_index, event.fraction)?,
        ),
        code => {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 returned unknown localization code {code}"
            )))
        }
    };
    let kind = match event.kind {
        RESIDENT_CUDA_GEOMETRY_PLANE_V2 => {
            observation_planes.get(descriptor_index).ok_or_else(|| {
                SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 references unknown observation-plane index {descriptor_index}"
                ))
            })?;
            NativeTransportEventKindV2::ObservationPlane {
                plane_index: descriptor_index,
                direction: decode_cuda_direction_v2(event.direction)?,
            }
        }
        RESIDENT_CUDA_GEOMETRY_APERTURE_V2 => {
            let aperture = apertures.get(descriptor_index).ok_or_else(|| {
                SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 references unknown aperture index {descriptor_index}"
                ))
            })?;
            let policy = match event.policy {
                RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2 => NativeTransportAperturePolicyV2::Absorb,
                RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2 => {
                    NativeTransportAperturePolicyV2::RecordAndAbsorb
                }
                code => {
                    return Err(SimulationError::BackendFailure(format!(
                        "resident CUDA geometry-v2 returned unknown aperture policy code {code}"
                    )))
                }
            };
            if policy != aperture.policy {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 policy disagrees with canonical aperture `{}`",
                    aperture.name
                )));
            }
            let outcome = match event.outcome {
                RESIDENT_CUDA_APERTURE_TRANSMITTED_V2 => {
                    NativeTransportApertureOutcomeV2::Transmitted
                }
                RESIDENT_CUDA_APERTURE_BLOCKED_V2 => NativeTransportApertureOutcomeV2::Blocked,
                code => {
                    return Err(SimulationError::BackendFailure(format!(
                        "resident CUDA geometry-v2 returned unknown aperture outcome code {code}"
                    )))
                }
            };
            NativeTransportEventKindV2::Aperture {
                aperture_index: descriptor_index,
                direction: decode_cuda_direction_v2(event.direction)?,
                outcome,
                policy,
            }
        }
        RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 => {
            let domain = tracking_domains.get(descriptor_index).ok_or_else(|| {
                SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 references unknown tracking-domain index {descriptor_index}"
                ))
            })?;
            if event.outcome != RESIDENT_CUDA_DOMAIN_EXITED_V2 {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 returned unknown tracking-domain outcome code {}",
                    event.outcome
                )));
            }
            let policy = decode_cuda_domain_policy_v2(event.policy)?;
            if policy != domain.policy {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 policy disagrees with canonical tracking domain `{}`",
                    domain.name
                )));
            }
            NativeTransportEventKindV2::DomainExit {
                domain_index: descriptor_index,
                policy,
            }
        }
        code => {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 returned unknown geometry kind code {code}"
            )))
        }
    };
    Ok(NativeTransportEventV2 {
        sequence: 0,
        particle_index,
        kind,
        localization,
        time_s,
        position_m: event.position_m,
        momentum_kg_m_s: event.momentum_kg_m_s,
    })
}

#[cfg(feature = "cuda")]
fn decode_cuda_geometry_statuses_v2(
    statuses: Vec<ResidentCudaGeometryParticleStatusV2>,
) -> Result<Vec<NativeTransportParticleStatusV2>, SimulationError> {
    statuses
        .into_iter()
        .map(|status| match status.status {
            RESIDENT_CUDA_PARTICLE_ACTIVE_V2 => Ok(NativeTransportParticleStatusV2::Active),
            RESIDENT_CUDA_PARTICLE_APERTURE_ABSORBED_V2 => {
                Ok(NativeTransportParticleStatusV2::ApertureAbsorbed)
            }
            RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2 => {
                Ok(NativeTransportParticleStatusV2::DomainExited)
            }
            code => Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 returned unknown particle status code {code}"
            ))),
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn apply_cuda_geometry_status_deltas_v2(
    statuses: &mut [NativeTransportParticleStatusV2],
    events: &[NativeTransportEventV2],
) -> Result<(), SimulationError> {
    for event in events {
        let next = match event.kind {
            NativeTransportEventKindV2::Aperture {
                outcome: NativeTransportApertureOutcomeV2::Blocked,
                ..
            } => Some(NativeTransportParticleStatusV2::ApertureAbsorbed),
            NativeTransportEventKindV2::DomainExit { .. } => {
                Some(NativeTransportParticleStatusV2::DomainExited)
            }
            NativeTransportEventKindV2::ObservationPlane { .. }
            | NativeTransportEventKindV2::Aperture {
                outcome: NativeTransportApertureOutcomeV2::Transmitted,
                ..
            } => None,
            NativeTransportEventKindV2::TimeLimit => {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA geometry event tail unexpectedly contained a host-owned time-limit event"
                        .to_owned(),
                ));
            }
        };
        let Some(next) = next else {
            continue;
        };
        let status = statuses.get_mut(event.particle_index).ok_or_else(|| {
            SimulationError::BackendFailure(
                "resident CUDA geometry event referenced an unknown particle status slot"
                    .to_owned(),
            )
        })?;
        match (*status, next) {
            (NativeTransportParticleStatusV2::Active, next) => *status = next,
            (current, next) if current == next => {}
            (
                NativeTransportParticleStatusV2::ApertureAbsorbed,
                NativeTransportParticleStatusV2::DomainExited,
            ) => {
                // A same-time blocked aperture is authoritative over domain
                // exits. Canonical event ordering places it first.
            }
            (current, next) => {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA geometry event tail attempted invalid lifecycle transition {current:?} -> {next:?}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn validate_cuda_geometry_status_counts_v2(
    statuses: &[NativeTransportParticleStatusV2],
    info: ResidentCudaGeometryV2Info,
) -> Result<(), SimulationError> {
    let mut active = 0_u64;
    let mut absorbed = 0_u64;
    let mut exited = 0_u64;
    for status in statuses {
        match status {
            NativeTransportParticleStatusV2::Active => active += 1,
            NativeTransportParticleStatusV2::ApertureAbsorbed => absorbed += 1,
            NativeTransportParticleStatusV2::DomainExited => exited += 1,
            NativeTransportParticleStatusV2::TimeLimit => {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA device-status validation received a host-owned time-limit status"
                        .to_owned(),
                ));
            }
        }
    }
    if active != info.active_count || absorbed != info.absorbed_count || exited != info.exited_count
    {
        return Err(SimulationError::BackendFailure(format!(
            "resident CUDA event-derived lifecycle counts ({active}, {absorbed}, {exited}) disagree with device telemetry ({}, {}, {})",
            info.active_count, info.absorbed_count, info.exited_count
        )));
    }
    Ok(())
}

impl NativeTransportSessionV2 {
    pub fn new(descriptor: NativeTransportSessionV2Descriptor) -> Result<Self, SimulationError> {
        Self::new_internal(NativeTransportSessionDescriptor {
            program: NativeTransportProgram::V2(descriptor.program),
            backend: descriptor.backend,
            precision: descriptor.precision,
            integrator: descriptor.integrator,
            particles: descriptor.particles,
            config: descriptor.config,
            observation_planes: descriptor.observation_planes,
            apertures: descriptor.apertures,
            tracking_domains: descriptor.tracking_domains,
            event_capacity: descriptor.event_capacity,
        })
    }

    fn new_internal(
        mut descriptor: NativeTransportSessionDescriptor,
    ) -> Result<Self, SimulationError> {
        descriptor.particles.validate()?;
        descriptor.config.validate()?;
        if u64::try_from(descriptor.event_capacity).is_err() {
            return Err(SimulationError::InvalidInput(
                "native transport v2 event capacity exceeds the u64 sequence range".to_owned(),
            ));
        }
        if descriptor.event_capacity == 0 {
            return Err(SimulationError::InvalidInput(
                "native transport v2 event capacity must be positive".to_owned(),
            ));
        }
        for plane in &descriptor.observation_planes {
            plane.validate()?;
        }
        for aperture in &descriptor.apertures {
            aperture.validate()?;
        }
        for domain in &descriptor.tracking_domains {
            domain.validate()?;
        }
        if matches!(
            descriptor.backend,
            NativeTransportSessionBackend::Cuda { .. }
        ) && descriptor.observation_planes.is_empty()
            && descriptor.apertures.is_empty()
            && descriptor.tracking_domains.is_empty()
        {
            return Err(SimulationError::InvalidInput(
                "native transport session v2 CUDA requires at least one observation plane, aperture, or tracking domain; no CPU fallback is permitted"
                    .to_owned(),
            ));
        }
        descriptor
            .observation_planes
            .sort_by(|left, right| left.name.cmp(&right.name));
        descriptor
            .apertures
            .sort_by(|left, right| left.name.cmp(&right.name));
        descriptor
            .tracking_domains
            .sort_by(|left, right| left.name.cmp(&right.name));
        let mut names = descriptor
            .observation_planes
            .iter()
            .map(|plane| plane.name.as_str())
            .chain(
                descriptor
                    .apertures
                    .iter()
                    .map(|aperture| aperture.name.as_str()),
            )
            .chain(
                descriptor
                    .tracking_domains
                    .iter()
                    .map(|domain| domain.name.as_str()),
            )
            .collect::<Vec<_>>();
        names.sort_unstable();
        if let Some(duplicate) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(SimulationError::InvalidInput(format!(
                "native transport v2 geometry name `{}` is duplicated",
                duplicate[0]
            )));
        }
        if descriptor.precision == Precision::Float32 {
            // Validate all rounded physical controls even when initial aperture
            // ownership completes the cohort without executing a step.
            F32Config::from_f64(descriptor.config)?;
        }
        let conservation_applicable = descriptor.program.electric_is_zero();
        let particles = executed_precision_particles(&descriptor.particles, descriptor.precision)?;
        let particle_count = particles.len();
        let initial_kinetic_energies_j = conservation_applicable
            .then(|| kinetic_energies(&particles, descriptor.config.mass_kg));
        let backend = descriptor.backend;
        let (runtime, particle_statuses, events, maximum_energy_drift) = match backend {
            NativeTransportSessionBackend::Cpu => {
                let prepared = match descriptor.program {
                    NativeTransportProgram::V2(program) => {
                        PreparedCpuStaticFieldProgram::V2(PreparedCpuStaticFieldProgramV2::new(
                            program,
                            descriptor.precision,
                            descriptor.integrator,
                        )?)
                    }
                    NativeTransportProgram::V3(program) => {
                        PreparedCpuStaticFieldProgram::V3(PreparedCpuStaticFieldProgramV3::new(
                            program,
                            descriptor.precision,
                            descriptor.integrator,
                        )?)
                    }
                };
                (
                    NativeTransportRuntimeV2::Cpu(prepared),
                    vec![NativeTransportParticleStatusV2::Active; particle_count],
                    Vec::new(),
                    conservation_applicable.then(|| vec![0.0; particle_count]),
                )
            }
            NativeTransportSessionBackend::Cuda { device_index } => {
                #[cfg(feature = "cuda")]
                {
                    let mut prepared = match descriptor.program {
                        NativeTransportProgram::V2(program) => PreparedCudaStaticFieldProgram::V2(
                            PreparedCudaStaticFieldProgramV2::new(
                                program,
                                descriptor.precision,
                                descriptor.integrator,
                                device_index,
                            )?,
                        ),
                        NativeTransportProgram::V3(program) => PreparedCudaStaticFieldProgram::V3(
                            PreparedCudaStaticFieldProgramV3::new(
                                program,
                                descriptor.precision,
                                descriptor.integrator,
                                device_index,
                            )?,
                        ),
                    };
                    match &mut prepared {
                        PreparedCudaStaticFieldProgram::V2(program) => {
                            program.load_resident_state(&particles)?
                        }
                        PreparedCudaStaticFieldProgram::V3(program) => {
                            program.load_resident_state(&particles)?
                        }
                    }
                    let encoded_planes = descriptor
                        .observation_planes
                        .iter()
                        .map(encode_cuda_plane_v2)
                        .collect::<Vec<_>>();
                    let encoded_apertures = descriptor
                        .apertures
                        .iter()
                        .map(encode_cuda_aperture_v2)
                        .collect::<Vec<_>>();
                    let encoded_domains = descriptor
                        .tracking_domains
                        .iter()
                        .map(encode_cuda_tracking_domain_v2)
                        .collect::<Vec<_>>();
                    prepared.configure_resident_geometry_v2(
                        &encoded_planes,
                        &encoded_apertures,
                        &encoded_domains,
                        descriptor.event_capacity,
                        conservation_applicable,
                        descriptor.config.mass_kg,
                    )?;
                    let mut events = prepared
                        .download_resident_geometry_events_v2()?
                        .into_iter()
                        .map(|event| {
                            decode_cuda_geometry_event_v2(
                                event,
                                &descriptor.observation_planes,
                                &descriptor.apertures,
                                &descriptor.tracking_domains,
                                descriptor.config.dt_s,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    sort_and_sequence(
                        &mut events,
                        0,
                        &descriptor.observation_planes,
                        &descriptor.apertures,
                        &descriptor.tracking_domains,
                    )?;
                    let geometry_info = prepared.resident_geometry_info_v2()?;
                    let mut statuses =
                        vec![NativeTransportParticleStatusV2::Active; particle_count];
                    apply_cuda_geometry_status_deltas_v2(&mut statuses, &events)?;
                    validate_cuda_geometry_status_counts_v2(&statuses, geometry_info)?;
                    let initially_completed = geometry_info.active_count == 0;
                    if initially_completed {
                        let terminal_statuses = decode_cuda_geometry_statuses_v2(
                            prepared.download_resident_geometry_statuses_v2()?,
                        )?;
                        if terminal_statuses != statuses {
                            return Err(SimulationError::BackendFailure(
                                "resident CUDA terminal initial lifecycle snapshot disagrees with event-derived statuses"
                                    .to_owned(),
                            ));
                        }
                    }
                    let maximum_energy_drift = if conservation_applicable && initially_completed {
                        Some(prepared.download_resident_geometry_energy_drift_v2()?)
                    } else {
                        None
                    };
                    (
                        NativeTransportRuntimeV2::Cuda(prepared),
                        statuses,
                        events,
                        maximum_energy_drift,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = device_index;
                    return Err(SimulationError::BackendUnavailable(
                        "native transport session v2 CUDA support was not compiled; no CPU fallback is permitted"
                            .to_owned(),
                    ));
                }
            }
        };
        let initially_completed = !particle_statuses
            .iter()
            .any(|status| *status == NativeTransportParticleStatusV2::Active);
        let mut session = Self {
            runtime,
            backend,
            precision: descriptor.precision,
            integrator: descriptor.integrator,
            terminal_config: descriptor.config,
            particles,
            particle_statuses,
            observation_planes: descriptor.observation_planes,
            apertures: descriptor.apertures,
            tracking_domains: descriptor.tracking_domains,
            event_capacity: descriptor.event_capacity,
            events,
            advanced_steps: 0,
            advance_call_count: 0,
            state: NativeTransportSessionV2State::Ready,
            failure_kind: None,
            particles_available: backend == NativeTransportSessionBackend::Cpu
                || initially_completed,
            conservation_applicable,
            initial_kinetic_energies_j,
            maximum_relative_kinetic_energy_drift_by_particle: maximum_energy_drift,
        };
        if backend == NativeTransportSessionBackend::Cpu {
            session
                .stage_initial_ownership()
                .map_err(|failure| failure.error)?;
        }
        if session.active_particle_count() == 0 {
            session.state = NativeTransportSessionV2State::Completed;
        }
        Ok(session)
    }

    pub fn version(&self) -> &'static str {
        NATIVE_TRANSPORT_SESSION_V2_VERSION
    }

    pub fn state(&self) -> NativeTransportSessionV2State {
        self.state
    }

    /// Return host particle state only when it is authoritative. CUDA keeps
    /// active state device-resident and performs its sole state download at
    /// terminal completion.
    pub fn particles(&self) -> Result<ParticleBatch, SimulationError> {
        if !self.particles_available {
            return Err(SimulationError::InvalidInput(
                "native transport session v2 CUDA particle state is device-resident and is exposed only at terminal completion"
                    .to_owned(),
            ));
        }
        Ok(self.particles.clone())
    }

    pub fn particle_statuses(&self) -> &[NativeTransportParticleStatusV2] {
        &self.particle_statuses
    }

    pub fn events(&self) -> &[NativeTransportEventV2] {
        &self.events
    }

    pub fn observation_planes(&self) -> &[NativeTransportObservationPlane] {
        &self.observation_planes
    }

    /// Canonical name-sorted descriptor slice used by aperture event indices.
    pub fn apertures(&self) -> &[NativeTransportApertureV2] {
        &self.apertures
    }

    /// Canonical name-sorted descriptor slice used by domain-exit indices.
    pub fn tracking_domains(&self) -> &[NativeTransportTrackingDomainV2] {
        &self.tracking_domains
    }

    pub fn advanced_steps(&self) -> u64 {
        self.advanced_steps
    }

    /// Per-particle maximum relative kinetic-energy drift over every
    /// committed accepted state. This diagnostic applies only to programs
    /// with structurally zero electric field and is exposed only once the
    /// complete cohort is terminal.
    pub fn maximum_relative_kinetic_energy_drift_by_particle(&self) -> Option<&[f64]> {
        if self.state != NativeTransportSessionV2State::Completed || !self.conservation_applicable {
            return None;
        }
        self.maximum_relative_kinetic_energy_drift_by_particle
            .as_deref()
    }

    pub fn info(&self) -> Result<NativeTransportSessionV2Info, SimulationError> {
        let active_particle_count = self.active_particle_count();
        let aperture_absorbed_particle_count = self
            .particle_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::ApertureAbsorbed)
            .count();
        let domain_exit_particle_count = self
            .particle_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::DomainExited)
            .count();
        let time_limit_particle_count = self
            .particle_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::TimeLimit)
            .count();
        let (
            resident_state_bytes,
            state_upload_count,
            state_download_count,
            resident_geometry_bytes,
            descriptor_upload_count,
            event_download_count,
            event_record_download_count,
            event_download_bytes,
            status_download_count,
            status_record_download_count,
            status_download_bytes,
            event_overflow_count,
            resident_conservation_bytes,
            conservation_download_count,
        ) = match &self.runtime {
            NativeTransportRuntimeV2::Cpu(_) => {
                let resident_state_bytes = self
                    .particles
                    .len()
                    .checked_mul(6 * std::mem::size_of::<f64>())
                    .ok_or_else(|| {
                        SimulationError::BackendFailure(
                            "native transport v2 resident-state byte count overflowed".to_owned(),
                        )
                    })?;
                let resident_conservation_bytes = if self.conservation_applicable {
                    self.particles
                        .len()
                        .checked_mul(2 * std::mem::size_of::<f64>())
                        .ok_or_else(|| {
                            SimulationError::BackendFailure(
                                "native transport v2 conservation byte count overflowed".to_owned(),
                            )
                        })?
                } else {
                    0
                };
                (
                    resident_state_bytes,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    u64::from(
                        self.failure_kind == Some(NativeTransportSessionV2FailureKind::Capacity),
                    ),
                    resident_conservation_bytes,
                    0,
                )
            }
            #[cfg(feature = "cuda")]
            NativeTransportRuntimeV2::Cuda(prepared) => {
                let resident = prepared.resident_info()?;
                let geometry = prepared.resident_geometry_info_v2()?;
                (
                    resident.resident_state_bytes,
                    resident.state_upload_count,
                    resident.state_download_count,
                    geometry.resident_geometry_bytes,
                    geometry.descriptor_upload_count,
                    geometry.event_download_count,
                    geometry.event_record_download_count,
                    geometry.event_download_bytes,
                    geometry.status_download_count,
                    geometry.status_record_download_count,
                    geometry.status_download_bytes,
                    geometry.overflow_count.max(u64::from(
                        self.failure_kind == Some(NativeTransportSessionV2FailureKind::Capacity),
                    )),
                    geometry.resident_conservation_bytes,
                    geometry.conservation_download_count,
                )
            }
        };
        Ok(NativeTransportSessionV2Info {
            backend: self.backend,
            precision: self.precision,
            integrator: self.integrator,
            particle_count: self.particles.len(),
            active_particle_count,
            aperture_absorbed_particle_count,
            domain_exit_particle_count,
            time_limit_particle_count,
            resident_state_bytes,
            event_capacity: self.event_capacity,
            event_count: self.events.len(),
            advance_call_count: self.advance_call_count,
            advanced_steps: self.advanced_steps,
            state_upload_count,
            state_download_count,
            resident_geometry_bytes,
            resident_aperture_bytes: resident_geometry_bytes,
            descriptor_upload_count,
            event_download_count,
            event_record_download_count,
            event_download_bytes,
            status_download_count,
            status_record_download_count,
            status_download_bytes,
            resident_conservation_bytes,
            conservation_download_count,
            conservation_applicable: self.conservation_applicable,
            conservation_available: self
                .maximum_relative_kinetic_energy_drift_by_particle()
                .is_some(),
            failure_kind: self.failure_kind,
            event_overflow_count,
        })
    }

    fn active_particle_count(&self) -> usize {
        self.particle_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::Active)
            .count()
    }

    fn stage_initial_ownership(&mut self) -> Result<(), AdvanceFailureV2> {
        let mut staged = Vec::new();
        let mut next_statuses = self.particle_statuses.clone();
        for (particle_index, status) in next_statuses.iter_mut().enumerate() {
            let position_m = particle_position(&self.particles, particle_index);
            let momentum_kg_m_s = particle_momentum(&self.particles, particle_index);
            let mut blocked = false;
            let mut outside_domain = false;
            for (plane_index, plane) in self.observation_planes.iter().enumerate() {
                let distance = signed_distance(
                    "observation plane",
                    &plane.name,
                    plane.origin_m,
                    plane.normal,
                    position_m,
                )?;
                if distance == 0.0 && observation_contains(plane, position_m)? {
                    push_staged_event(
                        &mut staged,
                        0,
                        self.event_capacity,
                        NativeTransportEventV2 {
                            sequence: 0,
                            particle_index,
                            kind: NativeTransportEventKindV2::ObservationPlane {
                                plane_index,
                                direction: direction(momentum_kg_m_s, plane.normal)?,
                            },
                            localization: NativeTransportEventLocalizationV2::InitialStateOwnership,
                            time_s: 0.0,
                            position_m,
                            momentum_kg_m_s,
                        },
                    )?;
                }
            }
            for (aperture_index, aperture) in self.apertures.iter().enumerate() {
                let distance = signed_distance(
                    "aperture",
                    &aperture.name,
                    aperture.origin_m,
                    aperture.normal,
                    position_m,
                )?;
                if distance != 0.0 {
                    continue;
                }
                let outcome = if aperture.opening_contains(position_m)? {
                    NativeTransportApertureOutcomeV2::Transmitted
                } else {
                    blocked = true;
                    NativeTransportApertureOutcomeV2::Blocked
                };
                push_staged_event(
                    &mut staged,
                    0,
                    self.event_capacity,
                    NativeTransportEventV2 {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKindV2::Aperture {
                            aperture_index,
                            direction: direction(momentum_kg_m_s, aperture.normal)?,
                            outcome,
                            policy: aperture.policy,
                        },
                        localization: NativeTransportEventLocalizationV2::InitialStateOwnership,
                        time_s: 0.0,
                        position_m,
                        momentum_kg_m_s,
                    },
                )?;
            }
            for (domain_index, domain) in self.tracking_domains.iter().enumerate() {
                if domain.contains_closed(position_m)? {
                    continue;
                }
                outside_domain = true;
                push_staged_event(
                    &mut staged,
                    0,
                    self.event_capacity,
                    NativeTransportEventV2 {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKindV2::DomainExit {
                            domain_index,
                            policy: domain.policy,
                        },
                        localization: NativeTransportEventLocalizationV2::InitialStateOwnership,
                        time_s: 0.0,
                        position_m,
                        momentum_kg_m_s,
                    },
                )?;
            }
            if blocked {
                *status = NativeTransportParticleStatusV2::ApertureAbsorbed;
            } else if outside_domain {
                *status = NativeTransportParticleStatusV2::DomainExited;
            }
        }
        sort_and_sequence(
            &mut staged,
            0,
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
        )?;
        self.events = staged;
        self.particle_statuses = next_statuses;
        Ok(())
    }

    /// Advance up to `steps` fixed outer steps. The request is rejected if it
    /// exceeds the remaining time-limit budget. All physical state, statuses,
    /// events, counters, and completed-step accounting commit together only
    /// after the full requested transaction succeeds. If every particle is
    /// absorbed, the transaction commits early after the responsible step.
    pub fn advance(&mut self, steps: u64) -> Result<NativeTransportAdvanceV2, SimulationError> {
        match self.state {
            NativeTransportSessionV2State::Closed => {
                return Err(SimulationError::BackendFailure(
                    "native transport v2 session is closed".to_owned(),
                ));
            }
            NativeTransportSessionV2State::Completed => {
                return Err(SimulationError::InvalidInput(
                    "native transport v2 session is already complete".to_owned(),
                ));
            }
            NativeTransportSessionV2State::Failed => {
                return Err(SimulationError::BackendFailure(
                    "native transport v2 session is failed and cannot be advanced".to_owned(),
                ));
            }
            NativeTransportSessionV2State::Ready | NativeTransportSessionV2State::Active => {}
        }
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "native transport v2 advance steps must be greater than zero".to_owned(),
            ));
        }
        let Some(remaining) = self.terminal_config.steps.checked_sub(self.advanced_steps) else {
            self.state = NativeTransportSessionV2State::Failed;
            self.failure_kind = Some(NativeTransportSessionV2FailureKind::Backend);
            return Err(SimulationError::BackendFailure(
                "native transport v2 step accounting underflowed".to_owned(),
            ));
        };
        if steps > remaining {
            return Err(SimulationError::InvalidInput(format!(
                "native transport v2 advance of {steps} steps exceeds {remaining} steps remaining"
            )));
        }
        let Some(next_call_count) = self.advance_call_count.checked_add(1) else {
            self.state = NativeTransportSessionV2State::Failed;
            self.failure_kind = Some(NativeTransportSessionV2FailureKind::Backend);
            return Err(SimulationError::BackendFailure(
                "native transport v2 advance-call counter overflowed".to_owned(),
            ));
        };

        let transaction = match self.backend {
            NativeTransportSessionBackend::Cpu => self.advance_transaction(steps),
            NativeTransportSessionBackend::Cuda { .. } => {
                #[cfg(feature = "cuda")]
                {
                    self.advance_cuda_transaction(steps)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(AdvanceFailureV2::from(SimulationError::BackendUnavailable(
                        "native transport session v2 CUDA support is not compiled".to_owned(),
                    )))
                }
            }
        };
        let (
            next_particles,
            next_statuses,
            mut staged_events,
            advanced_steps,
            next_maximum_energy_drift,
        ) = match transaction {
            Ok(value) => value,
            Err(failure) => {
                self.state = NativeTransportSessionV2State::Failed;
                self.failure_kind = Some(failure.kind);
                return Err(failure.error);
            }
        };
        if let Err(error) = sort_and_sequence(
            &mut staged_events,
            self.events.len(),
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
        ) {
            let failure = AdvanceFailureV2::from(error);
            self.state = NativeTransportSessionV2State::Failed;
            self.failure_kind = Some(failure.kind);
            return Err(failure.error);
        }
        if let Err(error) = self.events.try_reserve(staged_events.len()) {
            self.state = NativeTransportSessionV2State::Failed;
            self.failure_kind = Some(NativeTransportSessionV2FailureKind::Backend);
            return Err(SimulationError::BackendFailure(format!(
                "native transport v2 event allocation failed before commit: {error}"
            )));
        }
        let Some(next_advanced_steps) = self.advanced_steps.checked_add(advanced_steps) else {
            self.state = NativeTransportSessionV2State::Failed;
            self.failure_kind = Some(NativeTransportSessionV2FailureKind::Backend);
            return Err(SimulationError::BackendFailure(
                "native transport v2 step accounting overflowed before commit".to_owned(),
            ));
        };
        let events_added = staged_events.len();
        self.particles = next_particles;
        self.particle_statuses = next_statuses;
        self.maximum_relative_kinetic_energy_drift_by_particle = next_maximum_energy_drift;
        self.events.extend(staged_events);
        self.advanced_steps = next_advanced_steps;
        self.advance_call_count = next_call_count;
        let active_particle_count = self.active_particle_count();
        let completed = active_particle_count == 0;
        if completed {
            self.particles_available = true;
        }
        self.state = if completed {
            NativeTransportSessionV2State::Completed
        } else {
            NativeTransportSessionV2State::Active
        };
        Ok(NativeTransportAdvanceV2 {
            requested_steps: steps,
            advanced_steps,
            events_added,
            active_particle_count,
            completed,
        })
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::type_complexity)]
    fn advance_cuda_transaction(
        &mut self,
        requested_steps: u64,
    ) -> Result<
        (
            ParticleBatch,
            Vec<NativeTransportParticleStatusV2>,
            Vec<NativeTransportEventV2>,
            u64,
            Option<Vec<f64>>,
        ),
        AdvanceFailureV2,
    > {
        let event_offset = self.events.len();
        let (advanced_steps, raw_events, geometry_info) = {
            let NativeTransportRuntimeV2::Cuda(prepared) = &mut self.runtime else {
                return Err(SimulationError::BackendFailure(
                    "native transport v2 CUDA transaction was invoked for a CPU runtime".to_owned(),
                )
                .into());
            };
            let advanced_steps =
                prepared.advance_resident_geometry_v2(self.terminal_config, requested_steps)?;
            let raw_events = prepared.download_resident_geometry_events_v2_from(event_offset)?;
            let geometry_info = prepared.resident_geometry_info_v2()?;
            (advanced_steps, raw_events, geometry_info)
        };
        let mut staged_events = raw_events
            .into_iter()
            .map(|event| {
                decode_cuda_geometry_event_v2(
                    event,
                    &self.observation_planes,
                    &self.apertures,
                    &self.tracking_domains,
                    self.terminal_config.dt_s,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        sort_and_sequence(
            &mut staged_events,
            event_offset,
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
        )?;
        let mut statuses = self.particle_statuses.clone();
        apply_cuda_geometry_status_deltas_v2(&mut statuses, &staged_events)?;
        validate_cuda_geometry_status_counts_v2(&statuses, geometry_info)?;
        let next_global_steps =
            self.advanced_steps
                .checked_add(advanced_steps)
                .ok_or_else(|| {
                    SimulationError::BackendFailure(
                        "native transport v2 CUDA step accounting overflowed".to_owned(),
                    )
                })?;
        let active_count = statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::Active)
            .count();
        let all_terminal = active_count == 0;
        let reached_time_limit = next_global_steps == self.terminal_config.steps;
        if reached_time_limit {
            let prospective = self
                .events
                .len()
                .checked_add(staged_events.len())
                .and_then(|count| count.checked_add(active_count))
                .ok_or_else(|| {
                    AdvanceFailureV2::capacity(SimulationError::BackendFailure(
                        "native transport v2 CUDA terminal event accounting overflowed".to_owned(),
                    ))
                })?;
            if prospective > self.event_capacity {
                return Err(AdvanceFailureV2::capacity(
                    SimulationError::BackendFailure(format!(
                        "native transport v2 total event capacity {} was exceeded by terminal time-limit events",
                        self.event_capacity
                    )),
                ));
            }
        }
        let terminal = all_terminal || reached_time_limit;
        let (particles, maximum_energy_drift) = if terminal {
            let NativeTransportRuntimeV2::Cuda(prepared) = &mut self.runtime else {
                unreachable!("CUDA runtime variant changed during one transaction")
            };
            let terminal_statuses = decode_cuda_geometry_statuses_v2(
                prepared.download_resident_geometry_statuses_v2()?,
            )?;
            if terminal_statuses != statuses {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA terminal lifecycle snapshot disagrees with event-derived statuses"
                        .to_owned(),
                )
                .into());
            }
            let particles = prepared.download_resident_state()?.0;
            let maximum_energy_drift = if self.conservation_applicable {
                Some(prepared.download_resident_geometry_energy_drift_v2()?)
            } else {
                None
            };
            (particles, maximum_energy_drift)
        } else {
            (
                self.particles.clone(),
                self.maximum_relative_kinetic_energy_drift_by_particle
                    .clone(),
            )
        };
        if reached_time_limit {
            let time_s = fixed_step_boundary_time(self.terminal_config.dt_s, next_global_steps)?;
            for (particle_index, status) in statuses.iter_mut().enumerate() {
                if *status != NativeTransportParticleStatusV2::Active {
                    continue;
                }
                push_staged_event(
                    &mut staged_events,
                    self.events.len(),
                    self.event_capacity,
                    NativeTransportEventV2 {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKindV2::TimeLimit,
                        localization: NativeTransportEventLocalizationV2::FixedTimeLimit {
                            completed_steps: next_global_steps,
                        },
                        time_s,
                        position_m: particle_position(&particles, particle_index),
                        momentum_kg_m_s: particle_momentum(&particles, particle_index),
                    },
                )?;
                *status = NativeTransportParticleStatusV2::TimeLimit;
            }
        }
        Ok((
            particles,
            statuses,
            staged_events,
            advanced_steps,
            maximum_energy_drift,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn advance_transaction(
        &self,
        requested_steps: u64,
    ) -> Result<
        (
            ParticleBatch,
            Vec<NativeTransportParticleStatusV2>,
            Vec<NativeTransportEventV2>,
            u64,
            Option<Vec<f64>>,
        ),
        AdvanceFailureV2,
    > {
        let mut particles = self.particles.clone();
        let mut statuses = self.particle_statuses.clone();
        let mut staged_events = Vec::new();
        let mut advanced_steps = 0_u64;
        let mut maximum_energy_drift = self
            .maximum_relative_kinetic_energy_drift_by_particle
            .clone();
        let one_step_config = SimulationConfig {
            steps: 1,
            ..self.terminal_config
        };

        while advanced_steps < requested_steps {
            let active_indices = statuses
                .iter()
                .enumerate()
                .filter_map(|(index, status)| {
                    (*status == NativeTransportParticleStatusV2::Active).then_some(index)
                })
                .collect::<Vec<_>>();
            if active_indices.is_empty() {
                break;
            }
            let before = executed_precision_particles(
                &gather_particles(&particles, &active_indices)?,
                self.precision,
            )?;
            let after = match &self.runtime {
                NativeTransportRuntimeV2::Cpu(prepared) => {
                    prepared
                        .run(before.clone(), one_step_config, 0.0)?
                        .particles
                }
                #[cfg(feature = "cuda")]
                NativeTransportRuntimeV2::Cuda(_) => {
                    return Err(SimulationError::BackendFailure(
                        "native transport v2 CPU transaction was invoked for a CUDA runtime"
                            .to_owned(),
                    )
                    .into())
                }
            };
            for (local_index, particle_index) in active_indices.iter().copied().enumerate() {
                set_particle(
                    &mut particles,
                    particle_index,
                    particle_position(&after, local_index),
                    particle_momentum(&after, local_index),
                );
            }
            let global_step = self
                .advanced_steps
                .checked_add(advanced_steps)
                .ok_or_else(|| {
                    SimulationError::BackendFailure(
                        "native transport v2 geometry step accounting overflowed".to_owned(),
                    )
                })?;
            for (local_index, particle_index) in active_indices.iter().copied().enumerate() {
                self.stage_particle_step_events(
                    &before,
                    &after,
                    local_index,
                    particle_index,
                    global_step,
                    &mut staged_events,
                    &mut particles,
                    &mut statuses,
                )?;
            }
            self.update_maximum_energy_drift(&particles, &mut maximum_energy_drift)?;
            advanced_steps = advanced_steps.checked_add(1).ok_or_else(|| {
                SimulationError::BackendFailure(
                    "native transport v2 local step accounting overflowed".to_owned(),
                )
            })?;
            if !statuses
                .iter()
                .any(|status| *status == NativeTransportParticleStatusV2::Active)
            {
                break;
            }
        }

        let next_global_steps =
            self.advanced_steps
                .checked_add(advanced_steps)
                .ok_or_else(|| {
                    SimulationError::BackendFailure(
                        "native transport v2 terminal step accounting overflowed".to_owned(),
                    )
                })?;
        if next_global_steps == self.terminal_config.steps {
            let time_s = fixed_step_boundary_time(self.terminal_config.dt_s, next_global_steps)?;
            for (particle_index, status) in statuses.iter_mut().enumerate() {
                if *status != NativeTransportParticleStatusV2::Active {
                    continue;
                }
                push_staged_event(
                    &mut staged_events,
                    self.events.len(),
                    self.event_capacity,
                    NativeTransportEventV2 {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKindV2::TimeLimit,
                        localization: NativeTransportEventLocalizationV2::FixedTimeLimit {
                            completed_steps: next_global_steps,
                        },
                        time_s,
                        position_m: particle_position(&particles, particle_index),
                        momentum_kg_m_s: particle_momentum(&particles, particle_index),
                    },
                )?;
                *status = NativeTransportParticleStatusV2::TimeLimit;
            }
        }
        Ok((
            particles,
            statuses,
            staged_events,
            advanced_steps,
            maximum_energy_drift,
        ))
    }

    fn update_maximum_energy_drift(
        &self,
        particles: &ParticleBatch,
        maximum_energy_drift: &mut Option<Vec<f64>>,
    ) -> Result<(), AdvanceFailureV2> {
        let Some(maxima) = maximum_energy_drift.as_mut() else {
            return Ok(());
        };
        let Some(initial) = self.initial_kinetic_energies_j.as_deref() else {
            return Err(SimulationError::BackendFailure(
                "native transport v2 conservation maxima exist without initial energies".to_owned(),
            )
            .into());
        };
        if initial.len() != particles.len() || maxima.len() != particles.len() {
            return Err(SimulationError::BackendFailure(
                "native transport v2 conservation vector length changed".to_owned(),
            )
            .into());
        }
        for ((maximum, initial_energy), current_energy) in maxima
            .iter_mut()
            .zip(initial.iter())
            .zip(kinetic_energies(particles, self.terminal_config.mass_kg))
        {
            let drift = (current_energy - initial_energy).abs()
                / initial_energy.abs().max(f64::MIN_POSITIVE);
            if !drift.is_finite() {
                return Err(SimulationError::NumericalFailure(
                    "native transport v2 kinetic-energy drift became non-finite".to_owned(),
                )
                .into());
            }
            *maximum = maximum.max(drift);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_particle_step_events(
        &self,
        before: &ParticleBatch,
        after: &ParticleBatch,
        local_index: usize,
        particle_index: usize,
        global_step: u64,
        staged_events: &mut Vec<NativeTransportEventV2>,
        resident_particles: &mut ParticleBatch,
        statuses: &mut [NativeTransportParticleStatusV2],
    ) -> Result<(), AdvanceFailureV2> {
        let before_position = particle_position(before, local_index);
        let after_position = particle_position(after, local_index);
        let before_momentum = particle_momentum(before, local_index);
        let after_momentum = particle_momentum(after, local_index);
        let mut candidates = Vec::new();

        for (plane_index, plane) in self.observation_planes.iter().enumerate() {
            let before_distance = signed_distance(
                "observation plane",
                &plane.name,
                plane.origin_m,
                plane.normal,
                before_position,
            )?;
            let after_distance = signed_distance(
                "observation plane",
                &plane.name,
                plane.origin_m,
                plane.normal,
                after_position,
            )?;
            if !strict_later_bracket(before_distance, after_distance) {
                continue;
            }
            let alpha = chord_fraction(before_distance, after_distance)?;
            let position_m = interpolate(before_position, after_position, alpha);
            if !position_m.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "native transport v2 observation plane `{}` produced a non-finite chord position",
                    plane.name
                ))
                .into());
            }
            if !observation_contains(plane, position_m)? {
                continue;
            }
            let momentum_kg_m_s = interpolate(before_momentum, after_momentum, alpha);
            if !momentum_kg_m_s.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "native transport v2 observation plane `{}` produced non-finite chord momentum",
                    plane.name
                ))
                .into());
            }
            self.push_geometry_candidate(
                &mut candidates,
                alpha,
                plane.name.clone(),
                particle_index,
                NativeTransportEventKindV2::ObservationPlane {
                    plane_index,
                    direction: direction(momentum_kg_m_s, plane.normal)?,
                },
                global_step,
                position_m,
                momentum_kg_m_s,
                false,
            )?;
        }

        for (aperture_index, aperture) in self.apertures.iter().enumerate() {
            let before_distance = signed_distance(
                "aperture",
                &aperture.name,
                aperture.origin_m,
                aperture.normal,
                before_position,
            )?;
            let after_distance = signed_distance(
                "aperture",
                &aperture.name,
                aperture.origin_m,
                aperture.normal,
                after_position,
            )?;
            if !strict_later_bracket(before_distance, after_distance) {
                continue;
            }
            let alpha = chord_fraction(before_distance, after_distance)?;
            let position_m = interpolate(before_position, after_position, alpha);
            if !position_m.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "native transport v2 aperture `{}` produced a non-finite chord position",
                    aperture.name
                ))
                .into());
            }
            let momentum_kg_m_s = interpolate(before_momentum, after_momentum, alpha);
            if !momentum_kg_m_s.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "native transport v2 aperture `{}` produced non-finite chord momentum",
                    aperture.name
                ))
                .into());
            }
            let outcome = if aperture.opening_contains(position_m)? {
                NativeTransportApertureOutcomeV2::Transmitted
            } else {
                NativeTransportApertureOutcomeV2::Blocked
            };
            self.push_geometry_candidate(
                &mut candidates,
                alpha,
                aperture.name.clone(),
                particle_index,
                NativeTransportEventKindV2::Aperture {
                    aperture_index,
                    direction: direction(momentum_kg_m_s, aperture.normal)?,
                    outcome,
                    policy: aperture.policy,
                },
                global_step,
                position_m,
                momentum_kg_m_s,
                outcome == NativeTransportApertureOutcomeV2::Blocked,
            )?;
        }

        for (domain_index, domain) in self.tracking_domains.iter().enumerate() {
            if !domain.contains_closed(before_position)?
                || domain.contains_closed(after_position)?
            {
                continue;
            }
            let alpha =
                domain
                    .shape
                    .first_exit_fraction(&domain.name, before_position, after_position)?;
            let position_m = interpolate(before_position, after_position, alpha);
            let momentum_kg_m_s = interpolate(before_momentum, after_momentum, alpha);
            if !position_m.iter().all(|value| value.is_finite())
                || !momentum_kg_m_s.iter().all(|value| value.is_finite())
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "native transport v2 tracking domain `{}` produced a non-finite chord state",
                    domain.name
                ))
                .into());
            }
            self.push_geometry_candidate(
                &mut candidates,
                alpha,
                domain.name.clone(),
                particle_index,
                NativeTransportEventKindV2::DomainExit {
                    domain_index,
                    policy: domain.policy,
                },
                global_step,
                position_m,
                momentum_kg_m_s,
                true,
            )?;
        }

        candidates.sort_by(|left, right| {
            left.alpha
                .total_cmp(&right.alpha)
                .then_with(|| {
                    event_kind_priority(left.event.kind).cmp(&event_kind_priority(right.event.kind))
                })
                .then_with(|| left.component_name.cmp(&right.component_name))
        });
        let first_terminal = candidates.iter().position(|candidate| candidate.blocks);
        let terminal_alpha = first_terminal.map(|index| candidates[index].alpha);
        for candidate in &candidates {
            if terminal_alpha.is_some_and(|alpha| candidate.alpha.total_cmp(&alpha).is_gt()) {
                continue;
            }
            push_staged_event(
                staged_events,
                self.events.len(),
                self.event_capacity,
                candidate.event.clone(),
            )?;
        }
        if let Some(terminal_index) = first_terminal {
            let terminal = &candidates[terminal_index].event;
            // Event localization is retained in binary64 for deterministic
            // geometry provenance, but the resident terminal state must obey
            // the selected execution precision just like an accepted pusher
            // endpoint and the CUDA State buffer do.
            let (terminal_position_m, terminal_momentum_kg_m_s) =
                if self.precision == Precision::Float32 {
                    (
                        quantize_vector_to_f32(
                            "native transport v2 terminal particle position",
                            terminal.position_m,
                        )?,
                        quantize_vector_to_f32(
                            "native transport v2 terminal particle momentum",
                            terminal.momentum_kg_m_s,
                        )?,
                    )
                } else {
                    (terminal.position_m, terminal.momentum_kg_m_s)
                };
            set_particle(
                resident_particles,
                particle_index,
                terminal_position_m,
                terminal_momentum_kg_m_s,
            );
            statuses[particle_index] = match terminal.kind {
                NativeTransportEventKindV2::Aperture {
                    outcome: NativeTransportApertureOutcomeV2::Blocked,
                    ..
                } => NativeTransportParticleStatusV2::ApertureAbsorbed,
                NativeTransportEventKindV2::DomainExit { .. } => {
                    NativeTransportParticleStatusV2::DomainExited
                }
                NativeTransportEventKindV2::ObservationPlane { .. }
                | NativeTransportEventKindV2::Aperture {
                    outcome: NativeTransportApertureOutcomeV2::Transmitted,
                    ..
                }
                | NativeTransportEventKindV2::TimeLimit => {
                    return Err(SimulationError::BackendFailure(
                        "native transport v2 selected a non-terminal geometry candidate".to_owned(),
                    )
                    .into())
                }
            };
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_geometry_candidate(
        &self,
        candidates: &mut Vec<GeometryCandidateV2>,
        alpha: f64,
        component_name: String,
        particle_index: usize,
        kind: NativeTransportEventKindV2,
        global_step: u64,
        position_m: [f64; 3],
        momentum_kg_m_s: [f64; 3],
        blocks: bool,
    ) -> Result<(), SimulationError> {
        let time_s = fixed_step_chord_time(self.terminal_config.dt_s, global_step, alpha)?;
        candidates.try_reserve(1).map_err(|error| {
            SimulationError::BackendFailure(format!(
                "native transport v2 geometry candidate allocation failed: {error}"
            ))
        })?;
        candidates.push(GeometryCandidateV2 {
            alpha,
            component_name,
            event: NativeTransportEventV2 {
                sequence: 0,
                particle_index,
                kind,
                localization: NativeTransportEventLocalizationV2::AcceptedStepChord {
                    step_index: global_step,
                    fraction: alpha,
                },
                time_s,
                position_m,
                momentum_kg_m_s,
            },
            blocks,
        });
        Ok(())
    }

    /// Idempotently release session ownership. Resident particle/event records
    /// remain inspectable, but no further advance is permitted.
    pub fn close(&mut self) -> Result<bool, SimulationError> {
        let already_closed = self.state == NativeTransportSessionV2State::Closed;
        if !already_closed {
            #[cfg(feature = "cuda")]
            if let NativeTransportRuntimeV2::Cuda(prepared) = &mut self.runtime {
                prepared.close()?;
            }
        }
        self.state = NativeTransportSessionV2State::Closed;
        Ok(already_closed)
    }
}

fn map_layout_v3(
    program: &StaticFieldProgramV3,
    precision: Precision,
) -> Result<NativeTransportMapLayoutV3, SimulationError> {
    program.validate()?;
    let scalar_bytes = if precision == Precision::Float64 {
        8
    } else {
        4
    };
    let mut map_count = 0_usize;
    let mut axis_scalars = 0_usize;
    let mut field_scalars = 0_usize;
    for term in &program.terms {
        let StaticFieldTermV3::RectilinearMap(map) = term else {
            continue;
        };
        map_count = map_count.checked_add(1).ok_or_else(|| {
            SimulationError::InvalidInput("native transport v3 map count overflowed".to_owned())
        })?;
        axis_scalars = axis_scalars
            .checked_add(map.x_m.len())
            .and_then(|value| value.checked_add(map.y_m.len()))
            .and_then(|value| value.checked_add(map.z_m.len()))
            .ok_or_else(|| {
                SimulationError::InvalidInput(
                    "native transport v3 map-axis scalar count overflowed".to_owned(),
                )
            })?;
        let nodes = map
            .x_m
            .len()
            .checked_mul(map.y_m.len())
            .and_then(|value| value.checked_mul(map.z_m.len()))
            .ok_or_else(|| {
                SimulationError::InvalidInput(
                    "native transport v3 map node count overflowed".to_owned(),
                )
            })?;
        field_scalars = field_scalars
            .checked_add(nodes.checked_mul(6).ok_or_else(|| {
                SimulationError::InvalidInput(
                    "native transport v3 map-field scalar count overflowed".to_owned(),
                )
            })?)
            .ok_or_else(|| {
                SimulationError::InvalidInput(
                    "native transport v3 aggregate map-field scalar count overflowed".to_owned(),
                )
            })?;
    }
    let descriptor_bytes = map_count
        .checked_mul(STATIC_FIELD_PROGRAM_V3_MAP_DESCRIPTOR_BYTES)
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "native transport v3 map-descriptor byte count overflowed".to_owned(),
            )
        })?;
    let axis_bytes = axis_scalars.checked_mul(scalar_bytes).ok_or_else(|| {
        SimulationError::InvalidInput("native transport v3 map-axis bytes overflowed".to_owned())
    })?;
    let field_bytes = field_scalars.checked_mul(scalar_bytes).ok_or_else(|| {
        SimulationError::InvalidInput("native transport v3 map-field bytes overflowed".to_owned())
    })?;
    let total_bytes = descriptor_bytes
        .checked_add(axis_bytes)
        .and_then(|value| value.checked_add(field_bytes))
        .ok_or_else(|| {
            SimulationError::InvalidInput("native transport v3 map bytes overflowed".to_owned())
        })?;
    Ok(NativeTransportMapLayoutV3 {
        map_count,
        descriptor_bytes,
        axis_bytes,
        field_bytes,
        total_bytes,
    })
}

/// Map-aware session owner which deliberately reuses the frozen v2 geometry,
/// event, lifecycle, and transaction contracts.
#[derive(Debug)]
pub struct NativeTransportSessionV3 {
    inner: NativeTransportSessionV2,
    map_layout: NativeTransportMapLayoutV3,
    map_upload_count: u64,
}

impl NativeTransportSessionV3 {
    pub fn new(descriptor: NativeTransportSessionV3Descriptor) -> Result<Self, SimulationError> {
        let map_layout = map_layout_v3(&descriptor.program, descriptor.precision)?;
        let map_upload_count = u64::from(matches!(
            descriptor.backend,
            NativeTransportSessionBackend::Cuda { .. }
        ));
        let inner = NativeTransportSessionV2::new_internal(NativeTransportSessionDescriptor {
            program: NativeTransportProgram::V3(descriptor.program),
            backend: descriptor.backend,
            precision: descriptor.precision,
            integrator: descriptor.integrator,
            particles: descriptor.particles,
            config: descriptor.config,
            observation_planes: descriptor.observation_planes,
            apertures: descriptor.apertures,
            tracking_domains: descriptor.tracking_domains,
            event_capacity: descriptor.event_capacity,
        })?;
        Ok(Self {
            inner,
            map_layout,
            map_upload_count,
        })
    }

    pub fn state(&self) -> NativeTransportSessionV2State {
        self.inner.state()
    }

    pub fn particles(&self) -> Result<ParticleBatch, SimulationError> {
        self.inner.particles()
    }

    pub fn particle_statuses(&self) -> &[NativeTransportParticleStatusV2] {
        self.inner.particle_statuses()
    }

    pub fn events(&self) -> &[NativeTransportEventV2] {
        self.inner.events()
    }

    pub fn observation_planes(&self) -> &[NativeTransportObservationPlane] {
        self.inner.observation_planes()
    }

    pub fn apertures(&self) -> &[NativeTransportApertureV2] {
        self.inner.apertures()
    }

    pub fn tracking_domains(&self) -> &[NativeTransportTrackingDomainV2] {
        self.inner.tracking_domains()
    }

    pub fn advanced_steps(&self) -> u64 {
        self.inner.advanced_steps()
    }

    pub fn maximum_relative_kinetic_energy_drift_by_particle(&self) -> Option<&[f64]> {
        self.inner
            .maximum_relative_kinetic_energy_drift_by_particle()
    }

    pub fn info(&self) -> Result<NativeTransportSessionV3Info, SimulationError> {
        Ok(NativeTransportSessionV3Info {
            base: self.inner.info()?,
            map_count: self.map_layout.map_count,
            resident_map_descriptor_bytes: self.map_layout.descriptor_bytes,
            resident_map_axis_bytes: self.map_layout.axis_bytes,
            resident_map_field_bytes: self.map_layout.field_bytes,
            resident_map_bytes: self.map_layout.total_bytes,
            map_upload_count: self.map_upload_count,
        })
    }

    pub fn advance(&mut self, steps: u64) -> Result<NativeTransportAdvanceV2, SimulationError> {
        self.inner.advance(steps)
    }

    pub fn close(&mut self) -> Result<bool, SimulationError> {
        self.inner.close()
    }
}
